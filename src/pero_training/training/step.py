"""One optimizer step over accumulated microbatches on all ranks, with exact loss normalization.

The objective of a step is the mean of the per-line losses over all *feasible* lines of the step: every
microbatch of every rank. A microbatch contributes the sum of its per-line terms (``total``) and its
feasible count; gradients of the sums are accumulated locally, averaged over ranks by DDP (on the last
microbatch only) and then multiplied by ``world_size / global feasible count``. The result equals the
gradient of a single-process mean over the same lines, whatever the batch sizes, the number of excluded
lines on each rank or the split into microbatches (tested against a single-process reference).

Steps without any feasible line anywhere, and steps with a non-finite gradient norm, do not update the
model: parameters, mutable buffers (BatchNorm running statistics, which the forward passes changed; they
are restored from a snapshot), the optimizer (including AdamW weight decay and moments) and the
learning-rate step are left untouched. All ranks take the same decision because it is based on
all-reduced counts and on the synchronized gradients. Every rank runs the same number of
forward/backward passes and collectives in every step, also when its batches have no feasible line or
no valid frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import nn

from pero_training.config import ModelConfig
from pero_training.contracts import LineBatch, TargetBatch
from pero_training.models.ctc import ctc_loss
from pero_training.models.encoder_decoder import sequence_loss, teacher_forcing
from pero_training.text.tokenizer import CharTokenizer


@dataclass(frozen=True, slots=True)
class ObjectiveOutput:
    """``total``: sum of the per-line loss terms of a microbatch (with a gradient path, also when zero);
    ``feasible`` / ``excluded``: lines in / out of the loss; ``tokens``: target tokens of feasible lines.
    ``extra``: detached sums over lines for reporting (e.g. the parts of a combined loss); an objective
    returns the same keys for every microbatch on every rank."""

    total: torch.Tensor
    feasible: int
    excluded: int
    tokens: int
    extra: dict[str, torch.Tensor] = field(default_factory=dict)


class Objective(Protocol):
    def __call__(self, model: nn.Module, batch: LineBatch) -> ObjectiveOutput: ...


class CtcObjective:
    """Length-normalized CTC loss of a :class:`~pero_training.models.CtcModel` (see ``ctc_loss``)."""

    def __init__(self, tokenizer: CharTokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, model: nn.Module, batch: LineBatch) -> ObjectiveOutput:
        targets = self.tokenizer.targets(batch.texts)
        output = model(batch.images, batch.context_widths().to(batch.images.device))
        loss = ctc_loss(output, targets)
        total = loss.total
        if int(output.lengths.max()) == 0:
            # No sample has a valid frame, so the recurrent layers did not run. Keep every parameter in
            # the graph (with zero gradient) so that DDP's gradient reduction sees all of them.
            total = total + 0.0 * sum(p.sum() for p in model.parameters() if p.requires_grad)
        feasible = loss.feasible.cpu()
        return ObjectiveOutput(
            total,
            feasible=int(feasible.sum()),
            excluded=int((~feasible).sum()),
            tokens=int(targets.lengths[feasible].sum()),
        )


class SequenceObjective:
    """Teacher-forced, length-normalized cross-entropy of an
    :class:`~pero_training.models.encoder_decoder.EncoderDecoderModel` or a
    :class:`~pero_training.models.decoder_only.DecoderOnlyModel` (see ``sequence_loss``), plus
    ``ctc_weight`` times the length-normalized CTC loss of its auxiliary head, if it has one.

    The step's normalization stays the number of lines the decoder can learn from. A line with too few
    visual tokens for a CTC path adds no CTC term but keeps its decoder term; ``extra`` counts these lines
    (``ctc_infeasible``) and has the sums of both parts (``loss_decoder``, ``loss_ctc``, unweighted)."""

    def __init__(
        self, tokenizer: CharTokenizer, label_smoothing: float = 0.0, ctc_weight: float = 0.0
    ) -> None:
        self.tokenizer = tokenizer
        self.label_smoothing = label_smoothing
        self.ctc_weight = ctc_weight

    def __call__(self, model: nn.Module, batch: LineBatch) -> ObjectiveOutput:
        layout = self.tokenizer.layout
        assert layout.bos is not None
        targets = self.tokenizer.targets(batch.texts)
        inputs, outputs = teacher_forcing(targets, layout.bos, layout.pad)
        device = batch.images.device
        output = model(batch.images, batch.context_widths().to(device), inputs.to(device))
        loss = sequence_loss(output.logits, outputs, output.memory_lengths, layout.pad, self.label_smoothing)
        feasible = loss.feasible.cpu()
        total, extra = loss.total, {}
        if self.ctc_weight:
            assert output.ctc is not None
            # Padding beyond the target lengths is ignored; keep it inside the CTC classes anyway.
            blank = output.ctc.blank
            ctc = ctc_loss(output.ctc, TargetBatch(targets.ids.clamp(max=blank), targets.lengths, blank))
            total = total + self.ctc_weight * ctc.total
            extra = {
                "loss_decoder": loss.total.detach(),
                "loss_ctc": ctc.total.detach(),
                "ctc_infeasible": (feasible & ~ctc.feasible.cpu()).sum(),
            }
        return ObjectiveOutput(
            total,
            feasible=int(feasible.sum()),
            excluded=int((~feasible).sum()),
            tokens=int(targets.lengths[feasible].sum()),
            extra=extra,
        )


def build_objective(config: ModelConfig, tokenizer: CharTokenizer) -> Objective:
    if config.type == "ctc":
        return CtcObjective(tokenizer)
    assert config.decoder is not None
    ctc_weight = config.auxiliary_ctc.weight if config.auxiliary_ctc is not None else 0.0
    return SequenceObjective(tokenizer, config.decoder.label_smoothing, ctc_weight)


@dataclass(frozen=True, slots=True)
class StepResult:
    """Outcome of one step, identical on all ranks (counts are global). ``loss`` is the step objective
    (NaN when nothing was feasible); ``updated`` says whether the optimizer stepped; ``skipped`` gives
    the reason when not (``"no_feasible_lines"`` or ``"non_finite_gradient"``). ``extra``: the global sums
    of the objective's ``extra`` values."""

    loss: float
    feasible: int
    excluded: int
    tokens: int
    grad_norm: float
    updated: bool
    skipped: str | None = None
    extra: dict[str, float] = field(default_factory=dict)


def optimizer_step(
    fabric: Any,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    objective: Objective,
    microbatches: Sequence[LineBatch],
    lr: float,
    clip_norm: float | None = None,
    prepare: Callable[[LineBatch], LineBatch] | None = None,
) -> StepResult:
    """Forward/backward ``microbatches``, then update the model unless the step has no feasible line or a
    non-finite gradient. ``prepare`` moves a microbatch to the device (and augments it) just before its
    forward pass, so only one microbatch is on the device at a time; without it, microbatches must already
    be there. ``model`` and ``optimizer`` are set up by ``fabric``."""
    buffers = list(model.buffers())
    snapshot = [b.detach().clone() for b in buffers]

    def restore() -> None:
        with torch.no_grad():
            for buffer, saved in zip(buffers, snapshot, strict=True):
                buffer.copy_(saved)

    loss_sum = torch.zeros((), dtype=torch.float64, device=fabric.device)  # stays on the device
    local = torch.zeros(3, dtype=torch.float64)  # feasible, excluded, tokens
    extra_sums: dict[str, torch.Tensor] = {}
    for number, batch in enumerate(microbatches):
        last = number == len(microbatches) - 1
        if prepare is not None:
            batch = prepare(batch)
        with fabric.no_backward_sync(model, enabled=not last):
            output = objective(model, batch)
            fabric.backward(output.total)
        loss_sum += output.total.detach().double()
        local += torch.tensor([output.feasible, output.excluded, output.tokens], dtype=torch.float64)
        for name, value in output.extra.items():
            value = value.to(fabric.device).double()
            extra_sums[name] = extra_sums[name] + value if name in extra_sums else value
    names = sorted(extra_sums)
    reduced = torch.cat([loss_sum[None], local.to(fabric.device), *(extra_sums[n][None] for n in names)])
    summed = fabric.all_reduce(reduced, reduce_op="sum").cpu()
    step_loss_sum = float(summed[0])
    feasible, excluded, tokens = (int(v) for v in summed[1:4].tolist())
    extra = dict(zip(names, summed[4:].tolist(), strict=True))
    parameters = [p for p in model.parameters() if p.grad is not None]
    if feasible == 0:
        restore()
        optimizer.zero_grad(set_to_none=True)
        return StepResult(
            math.nan, feasible, excluded, tokens, grad_norm=0.0, updated=False, skipped="no_feasible_lines"
        )
    # DDP averaged the gradients of the local sums over ranks; make them the gradient of the global mean.
    torch._foreach_mul_([p.grad for p in parameters], fabric.world_size / feasible)  # type: ignore[misc]
    if clip_norm is not None:
        norm = fabric.clip_gradients(model, optimizer, max_norm=clip_norm, error_if_nonfinite=False)
    else:
        norm = torch.nn.utils.clip_grad_norm_(parameters, math.inf)
    grad_norm = float(norm)
    loss = step_loss_sum / feasible
    if not math.isfinite(grad_norm):
        restore()
        optimizer.zero_grad(set_to_none=True)
        return StepResult(
            loss,
            feasible,
            excluded,
            tokens,
            grad_norm=grad_norm,
            updated=False,
            skipped="non_finite_gradient",
        )
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return StepResult(loss, feasible, excluded, tokens, grad_norm=grad_norm, updated=True, extra=extra)


def learning_rate(step: int, steps: int, peak: float, kind: str, warmup: int, min_ratio: float) -> float:
    """Learning rate of optimizer step ``step`` (0-based): linear warmup to ``peak`` over ``warmup`` steps,
    then constant, or cosine/linear decay to ``min_ratio * peak`` at ``steps``."""
    if warmup and step < warmup:
        return peak * (step + 1) / warmup
    if kind == "constant":
        return peak
    progress = min(max((step - warmup) / max(steps - warmup, 1), 0.0), 1.0)
    if kind == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    elif kind == "linear":
        factor = 1.0 - progress
    else:
        raise ValueError(f"unknown schedule {kind!r}")
    return peak * (min_ratio + (1.0 - min_ratio) * factor)
