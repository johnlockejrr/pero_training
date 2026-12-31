"""Autoregressive encoder–decoder line recognizer: backbone → sequence encoder → Transformer decoder.

Classes follow PERO OCR's autoregressive layout (:class:`~pero_training.text.tokenizer.TokenLayout`): text
tokens ``0 .. N-1``, the sentence boundary ``N`` (begin and end of a line) and padding ``N + 1``.

* Training uses teacher forcing (:func:`teacher_forcing`): the decoder reads ``[boundary, t1 .. tn]`` and
  predicts ``[t1 .. tn, boundary]``; padding positions are ignored by the loss.
* :func:`sequence_loss` is the cross-entropy in FP32 averaged over the predicted tokens of each line (the
  end token included), so every line weighs the same, as with the CTC loss. Lines without any visual
  token have nothing to read and are excluded.
* :func:`greedy_generate` decodes greedily from the boundary token until every line has produced the
  boundary again or ``max_length`` tokens; padding is never generated. The decoder reruns over the whole
  prefix at every step (no key/value cache yet), exactly what PERO OCR's engine does with an export.

With ``model.auxiliary_ctc``, a CTC head (:attr:`EncoderDecoderModel.ctc_output`) predicts the text from
the encoder output, one distribution per visual token over the text tokens and a blank (PERO's CTC
layout: blank ``N``). It only serves the training loss; decoding and exports ignore it.

The decoder attends only to each sample's context tokens, so a line's transcription does not depend on
the other lines of its batch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from pero_training.config import ModelConfig
from pero_training.contracts import LineBatch, TargetBatch, VisualSequence, to_device
from pero_training.evaluation.evaluator import Prediction
from pero_training.models.attention import TransformerDecoder
from pero_training.models.backbone import build_backbone
from pero_training.models.ctc import CtcOutput, frame_logits
from pero_training.models.sequence import build_encoder
from pero_training.text.tokenizer import CharTokenizer, LayoutKind


@dataclass(slots=True)  # not frozen: Lightning Fabric converts the tensors of module outputs in place
class DecoderOutput:
    """Teacher-forced ``logits`` ``[B, L, classes]`` and the number of visual tokens the decoder could
    attend to per sample (``memory_lengths`` ``[B]``); ``ctc``: the output of the auxiliary CTC head, if
    the model has one."""

    logits: torch.Tensor
    memory_lengths: torch.Tensor
    ctc: CtcOutput | None = None


class EncoderDecoderModel(nn.Module):
    def __init__(self, config: ModelConfig, classes: int) -> None:
        super().__init__()
        if config.decoder is None:
            raise ValueError("an encoder-decoder model needs model.decoder")
        if classes < 3:
            raise ValueError("an encoder-decoder model needs at least one text class, boundary and padding")
        self.config = config
        self.classes = classes
        self.backbone = build_backbone(config.backbone)
        self.encoder = build_encoder(config.encoder, self.backbone.output_size)
        decoder = config.decoder
        self.decoder = TransformerDecoder(
            classes,
            self.encoder.output_size,
            decoder.dim,
            decoder.heads,
            decoder.layers,
            decoder.ff,
            decoder.dropout,
        )
        # Created last, so that the other parameters are initialized as without it.
        self.ctc_output: nn.Conv1d | None = None
        if config.auxiliary_ctc is not None:
            self.ctc_output = nn.Conv1d(
                self.encoder.output_size,
                classes - 1,  # the text classes and the blank
                config.output_kernel,
                padding=config.output_kernel // 2,
            )

    @property
    def boundary(self) -> int:
        return self.classes - 2

    @property
    def pad(self) -> int:
        return self.classes - 1

    @property
    def stride(self) -> int:
        return self.backbone.stride

    def encode(self, images: torch.Tensor, context_widths: torch.Tensor) -> VisualSequence:
        sequence: VisualSequence = self.encoder(self.backbone(images, context_widths))
        return sequence

    def decode(self, memory: VisualSequence, tokens: torch.Tensor) -> torch.Tensor:
        """Logits ``[B, L, classes]`` for decoder input ``tokens`` ``[B, L]``."""
        logits: torch.Tensor = self.decoder(tokens, memory.features, memory.lengths)
        return logits

    def forward(
        self, images: torch.Tensor, context_widths: torch.Tensor, tokens: torch.Tensor
    ) -> DecoderOutput:
        memory = self.encode(images, context_widths)
        ctc = frame_logits(self.ctc_output, memory) if self.ctc_output is not None else None
        return DecoderOutput(self.decode(memory, tokens), memory.lengths, ctc)


def teacher_forcing(targets: TargetBatch, boundary: int, pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Decoder inputs and expected outputs ``[B, L + 1]`` for text ``targets``: inputs ``[boundary, t1 ..
    tn, pad ..]``, outputs ``[t1 .. tn, boundary, pad ..]``."""
    ids, lengths = targets.ids, targets.lengths
    batch, width = ids.shape
    positions = torch.arange(width + 1)
    text = torch.cat([ids, ids.new_full((batch, 1), pad)], dim=1)
    text = text.masked_fill(positions[None, :] >= lengths[:, None], pad)
    outputs = text.masked_fill(positions[None, :] == lengths[:, None], boundary)
    inputs = torch.cat([ids.new_full((batch, 1), boundary), text[:, :-1]], dim=1)
    return inputs, outputs


@dataclass(frozen=True, slots=True)
class SequenceLoss:
    """``loss``: mean over the feasible lines of their mean token cross-entropy; 0 with a gradient path
    if no line is feasible. ``total``: the sum of the same per-line terms. ``feasible``: bool ``[B]``."""

    loss: torch.Tensor
    feasible: torch.Tensor
    total: torch.Tensor

    @property
    def excluded(self) -> int:
        return int((~self.feasible).sum())


def sequence_loss(
    logits: torch.Tensor,
    outputs: torch.Tensor,
    memory_lengths: torch.Tensor,
    pad: int,
    label_smoothing: float = 0.0,
) -> SequenceLoss:
    """Cross-entropy of ``logits`` ``[B, L, C]`` against ``outputs`` ``[B, L]`` (``pad`` ignored) in FP32.
    Lines whose memory is empty (``memory_lengths`` 0) are excluded."""
    outputs = to_device(outputs, logits.device)
    with torch.autocast(logits.device.type, enabled=False):
        per_token = nn.functional.cross_entropy(
            logits.float().transpose(1, 2),
            outputs,
            ignore_index=pad,
            reduction="none",
            label_smoothing=label_smoothing,
        )
    counts = (outputs != pad).sum(dim=1).clamp(min=1)
    per_line = per_token.sum(dim=1) / counts
    feasible = memory_lengths.to(logits.device) > 0
    weights = feasible.float()
    total = (per_line * weights).sum()
    return SequenceLoss(total / weights.sum().clamp(min=1), feasible, total)


@dataclass(frozen=True, slots=True)
class GeneratedLine:
    """Greedy decoding of one line: text token ``ids`` (without the boundary), the probability of the
    chosen tokens (the end included) averaged in the log domain (``confidence``), and whether the line
    ended with the boundary token within the length limit (``terminated``)."""

    ids: tuple[int, ...]
    confidence: float
    terminated: bool


def greedy_generate(
    decode: Callable[[VisualSequence, torch.Tensor], torch.Tensor],
    memory: VisualSequence,
    boundary: int,
    pad: int,
    max_length: int,
) -> list[GeneratedLine]:
    """Greedy decoding with ``decode(memory, tokens) -> logits [B, L, C]`` (e.g.
    :meth:`EncoderDecoderModel.decode`). Lines without visual tokens produce no text."""
    batch = memory.features.shape[0]
    device = memory.features.device
    tokens = torch.full((batch, 1), boundary, dtype=torch.int64, device=device)
    done = memory.lengths.to(device) == 0
    empty = done.clone()
    log_probability = torch.zeros(batch, dtype=torch.float64, device=device)
    produced = torch.zeros(batch, dtype=torch.int64, device=device)
    for _ in range(max_length):
        if bool(done.all()):
            break
        logits = decode(memory, tokens)[:, -1].float()
        logits[:, pad] = float("-inf")
        best, token = logits.log_softmax(dim=-1).max(dim=-1)
        alive = ~done
        log_probability += torch.where(alive, best.double(), 0.0)
        produced += alive.long()
        done = done | (token == boundary)
        tokens = torch.cat([tokens, token[:, None]], dim=1)
    lines = []
    for row, steps, total, ended, nothing in zip(
        tokens[:, 1:].tolist(),
        produced.tolist(),
        log_probability.tolist(),
        done.tolist(),
        empty.tolist(),
        strict=True,
    ):
        if nothing:
            lines.append(GeneratedLine((), 1.0, True))
            continue
        ids = row[: row.index(boundary)] if boundary in row[:steps] else row[:steps]
        confidence = float(torch.tensor(total / max(steps, 1)).exp())
        lines.append(GeneratedLine(tuple(ids), confidence, bool(ended)))
    return lines


class EncoderDecoderRecognizer:
    """A :class:`~pero_training.evaluation.Recognizer` for an encoder–decoder model: greedy decoding in
    eval mode, optionally under autocast with ``dtype``, up to ``max_length`` tokens per line (default:
    ``model.decoder.max_length``). ``unterminated`` counts lines cut by that limit.

    ``cached`` (default): decode with a key/value cache, and on CUDA with the step replayed as a CUDA
    graph unless ``graphs`` is False (`pero_training.models.cached_decoding`); otherwise rerun the decoder
    over the whole prefix at every step (:func:`greedy_generate`)."""

    def __init__(
        self,
        model: EncoderDecoderModel,
        tokenizer: CharTokenizer,
        dtype: torch.dtype | None = None,
        max_length: int | None = None,
        cached: bool = True,
        graphs: bool = True,
    ) -> None:
        if tokenizer.layout.kind is not LayoutKind.AUTOREGRESSIVE or tokenizer.layout.size != model.classes:
            raise ValueError(
                f"tokenizer with {tokenizer.layout.size} {tokenizer.layout.kind} classes does not match an "
                f"encoder-decoder model with {model.classes} classes"
            )
        assert model.config.decoder is not None
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.dtype = dtype
        self.max_length = max_length or model.config.decoder.max_length
        self.cached, self.graphs = cached, graphs
        self.unterminated = 0

    def __call__(self, batch: LineBatch) -> Sequence[Prediction]:
        device = batch.images.device
        autocast = torch.autocast(
            device.type, dtype=self.dtype or torch.float32, enabled=self.dtype is not None
        )
        with torch.no_grad(), autocast:
            memory = self.model.encode(batch.images, batch.context_widths().to(device))
            if self.cached:
                from pero_training.models.cached_decoding import CachedGreedyDecoder

                decoder = CachedGreedyDecoder(
                    self.model.decoder,
                    memory.features,
                    memory.lengths,
                    self.model.boundary,
                    self.model.pad,
                    self.max_length,
                    graphs=self.graphs,
                )
                lines = decoder.run()
            else:
                lines = greedy_generate(
                    self.model.decode, memory, self.model.boundary, self.model.pad, self.max_length
                )
        self.unterminated += sum(not line.terminated for line in lines)
        return [Prediction(self.tokenizer.decode(line.ids), line.confidence) for line in lines]


def build_encoder_decoder_model(config: ModelConfig, tokenizer: CharTokenizer) -> EncoderDecoderModel:
    if tokenizer.layout.kind is not LayoutKind.AUTOREGRESSIVE:
        raise ValueError("an encoder-decoder model needs a tokenizer with the autoregressive layout")
    return EncoderDecoderModel(config, tokenizer.layout.size)
