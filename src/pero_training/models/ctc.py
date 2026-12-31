"""CTC line recognizer: backbone → sequence encoder → 1D convolution to ``classes`` logits per frame.

Classes follow PERO OCR's CTC layout (:class:`~pero_training.text.tokenizer.TokenLayout`): text tokens
``0 .. N-1`` and the blank ``N`` last. Frame ``t`` is centred at input x ``offset + t·stride``; the number
of valid frames of a sample is its context length (:class:`~pero_training.contracts.VisualSequence`).

* :func:`ctc_loss` computes the loss in FP32 and excludes (and counts) samples whose targets cannot be
  aligned to their frames: a CTC path needs one frame per target token plus one blank between each pair
  of equal adjacent tokens.
* :func:`greedy_decode` takes the best class per frame, merges repeats and drops blanks; each token keeps
  the frames it came from, which map to crop x through the sample's placement.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from pero_training.config import ModelConfig
from pero_training.contracts import (
    LineBatch,
    SamplePlacement,
    TargetBatch,
    TokenSpan,
    VisualSequence,
    to_device,
)
from pero_training.evaluation.evaluator import Prediction
from pero_training.models.backbone import build_backbone
from pero_training.models.sequence import build_encoder
from pero_training.text.tokenizer import CharTokenizer, LayoutKind


@dataclass(slots=True)  # not frozen: Lightning Fabric converts the tensors of module outputs in place
class CtcOutput:
    """``logits`` ``[B, T, C]`` (blank = ``C - 1``) with valid frame ``lengths`` ``[B]`` and the frame
    positions: frame ``t`` is centred at input x ``offset + t * stride``."""

    logits: torch.Tensor
    lengths: torch.Tensor
    stride: float
    offset: float
    host_lengths: torch.Tensor | None = None  # the lengths on the CPU, if known (see VisualSequence)

    def cpu_lengths(self) -> torch.Tensor:
        return self.host_lengths if self.host_lengths is not None else self.lengths.cpu()

    @property
    def blank(self) -> int:
        return self.logits.shape[-1] - 1

    def log_probs(self) -> torch.Tensor:
        """Log-probabilities ``[B, T, C]`` in FP32; frames at or beyond ``lengths`` are padding."""
        return self.logits.float().log_softmax(dim=-1)

    def frame_to_input_x(self, frame: float) -> float:
        return self.offset + frame * self.stride


def frame_logits(output: nn.Conv1d, sequence: VisualSequence) -> CtcOutput:
    """Per-frame CTC logits of an encoder ``sequence`` (padding zeroed) by the convolution ``output``."""
    features = sequence.features.masked_fill(sequence.padding_mask()[..., None], 0.0)
    logits = output(features.transpose(1, 2)).transpose(1, 2)
    return CtcOutput(logits, sequence.lengths, sequence.stride, sequence.offset, sequence.host_lengths)


class CtcModel(nn.Module):
    def __init__(self, config: ModelConfig, classes: int) -> None:
        super().__init__()
        if classes < 2:
            raise ValueError("a CTC model needs at least one text class and the blank")
        self.config = config
        self.classes = classes
        self.backbone = build_backbone(config.backbone)
        self.encoder = build_encoder(config.encoder, self.backbone.output_size)
        self.output = nn.Conv1d(
            self.encoder.output_size, classes, config.output_kernel, padding=config.output_kernel // 2
        )

    @property
    def stride(self) -> int:
        return self.backbone.stride

    def encode(self, images: torch.Tensor, context_widths: torch.Tensor) -> VisualSequence:
        sequence: VisualSequence = self.encoder(self.backbone(images, context_widths))
        return sequence

    def forward(self, images: torch.Tensor, context_widths: torch.Tensor) -> CtcOutput:
        return frame_logits(self.output, self.encode(images, context_widths))


def required_frames(ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Minimum number of frames for each target ``[B, L]``: its length plus its adjacent repeats."""
    positions = torch.arange(ids.shape[1], device=ids.device)
    inside = positions[None, 1:] < lengths[:, None]
    repeats = ((ids[:, 1:] == ids[:, :-1]) & inside).sum(dim=1) if ids.shape[1] > 1 else 0
    return lengths + repeats


@dataclass(frozen=True, slots=True)
class CtcLoss:
    """``loss``: mean over the feasible samples of their CTC loss divided by target length (≥ 1); 0 with
    a gradient path if no sample is feasible. ``total``: the sum of the same per-sample terms (the
    numerator of ``loss``; training normalizes it by the feasible count of a whole optimizer step).
    ``feasible``: bool ``[B]``."""

    loss: torch.Tensor
    feasible: torch.Tensor
    total: torch.Tensor

    @property
    def excluded(self) -> int:
        return int((~self.feasible).sum())


def ctc_loss(output: CtcOutput, targets: TargetBatch) -> CtcLoss:
    """CTC loss in FP32 (autocast disabled). Samples that cannot be aligned to their frames are
    excluded from the loss and reported in ``feasible``; an empty target (all blanks) is valid."""
    # Lengths on the CPU: CUDA's ctc_loss reads them on the host, and would otherwise synchronize to copy them
    # there (in the forward and in the backward pass).
    lengths, target_lengths = output.cpu_lengths(), targets.lengths.cpu()
    feasible = required_frames(targets.ids.cpu(), target_lengths) <= lengths
    with torch.autocast(output.logits.device.type, enabled=False):
        log_probs = output.log_probs().transpose(0, 1)  # [T, B, C]
        per_sample = nn.functional.ctc_loss(
            log_probs,
            to_device(targets.ids, log_probs.device),
            lengths,
            target_lengths,
            blank=output.blank,
            reduction="none",
            zero_infinity=True,
        )
    weights = to_device(feasible, per_sample.device).float()
    normalized = per_sample / to_device(targets.lengths, per_sample.device).clamp(min=1)
    total = (normalized * weights).sum()
    return CtcLoss(total / weights.sum().clamp(min=1), feasible, total)


@dataclass(frozen=True, slots=True)
class DecodedLine:
    """Greedy decoding of one sample: text token ``ids``, the frame range ``[start, end)`` of each token
    and the per-frame probability of the best class averaged in the log domain (``confidence``)."""

    ids: tuple[int, ...]
    frames: tuple[tuple[int, int], ...]
    confidence: float


def greedy_decode(output: CtcOutput) -> list[DecodedLine]:
    """Best path decoding: argmax per valid frame, merge repeats, drop blanks."""
    log_probs = output.log_probs()
    best, classes = log_probs.max(dim=-1)
    best, classes, lengths = best.cpu(), classes.cpu(), output.lengths.cpu().tolist()
    blank = output.blank
    lines = []
    for sample, length in enumerate(lengths):
        path = classes[sample, :length].tolist()
        ids: list[int] = []
        frames: list[tuple[int, int]] = []
        previous = blank
        for frame, token in enumerate(path):
            if token != blank:
                if token == previous:
                    frames[-1] = (frames[-1][0], frame + 1)
                else:
                    ids.append(token)
                    frames.append((frame, frame + 1))
            previous = token
        confidence = float(best[sample, :length].mean().exp()) if length else 1.0
        lines.append(DecodedLine(tuple(ids), tuple(frames), confidence))
    return lines


def token_spans(line: DecodedLine, output: CtcOutput, placement: SamplePlacement) -> list[TokenSpan]:
    """Text spans of the decoded tokens with their extents in the crop frame of the sample's (single)
    source line: frames ``[start, end)`` cover input ``[offset + (start - 0.5)·stride, offset +
    (end - 0.5)·stride)``, clipped to the line slice."""
    line_slice = placement.slices[0]
    spans = []
    for number, (start, end) in enumerate(line.frames):
        x_start = output.frame_to_input_x(start - 0.5)
        x_end = output.frame_to_input_x(end - 0.5)
        crop_start = min(max(line_slice.input_to_crop(x_start), 0.0), float(line_slice.line_width))
        crop_end = min(max(line_slice.input_to_crop(x_end), 0.0), float(line_slice.line_width))
        spans.append(TokenSpan(number, number + 1, crop_start, crop_end))
    return spans


class CtcRecognizer:
    """A :class:`~pero_training.evaluation.Recognizer` for a CTC model: greedy decoding in eval mode,
    optionally under autocast with ``dtype``."""

    def __init__(self, model: CtcModel, tokenizer: CharTokenizer, dtype: torch.dtype | None = None) -> None:
        if tokenizer.layout.kind is not LayoutKind.CTC or tokenizer.layout.size != model.classes:
            raise ValueError(
                f"tokenizer with {tokenizer.layout.size} {tokenizer.layout.kind} classes does not match a "
                f"CTC model with {model.classes} classes"
            )
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.dtype = dtype

    def __call__(self, batch: LineBatch) -> Sequence[Prediction]:
        device = batch.images.device
        with torch.autocast(device.type, dtype=self.dtype or torch.float32, enabled=self.dtype is not None):
            output = self.model(batch.images, batch.context_widths().to(device))
        return [
            Prediction(self.tokenizer.decode(line.ids), line.confidence) for line in greedy_decode(output)
        ]


def build_ctc_model(config: ModelConfig, tokenizer: CharTokenizer) -> CtcModel:
    if tokenizer.layout.kind is not LayoutKind.CTC:
        raise ValueError("a CTC model needs a tokenizer with the CTC layout")
    return CtcModel(config, tokenizer.layout.size)
