"""Decoder-only line recognizer: one Transformer stack reads a visual prefix and then writes the text.

The backbone (and the optional sequence encoder, usually ``none``) gives one feature vector per horizontal
position; they are projected to the stack's width and form the **prefix**. The **text** follows: the
sentence boundary, then the text tokens (PERO's autoregressive layout, as the encoder–decoder: text
``0 .. N-1``, boundary ``N``, padding ``N + 1``). Each sample's sequence is ``[prefix (its own context
tokens), boundary, t1 .. tn]``; batch padding of the prefix is never attended to.

* **Attention** (:func:`attention_mask`): text tokens attend to the sample's whole prefix and to earlier
  text; prefix tokens attend to the whole prefix (``bidirectional``, the default) or only to earlier
  prefix tokens (``causal``, a plain causal decoder over the concatenation). Prefix tokens never see text.
* **Positions** are sinusoidal over the concatenation of each sample: prefix token ``t`` gets ``t``, text
  token ``i`` gets ``prefix length + i``, so a line's result does not depend on the other lines of its
  batch. A learned type vector marks prefix and text tokens.
* **Loss** is computed only on text positions (the model returns their logits; the objective is the
  encoder–decoder's, `pero_training.models.encoder_decoder.sequence_loss`).
* **Inference** (:class:`DecoderOnlyRecognizer`) runs the prefix once and keeps the keys and values of every
  layer (KV cache), then adds one text token per step. :meth:`DecoderOnlyModel.decode` reruns the whole
  sequence instead; both give the same results (tested).

The blocks are those of the encoder (`pero_training.models.attention.EncoderLayer`: pre-norm
self-attention and feed-forward), run here with explicit masks and caches.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch import nn

from pero_training.config import ModelConfig
from pero_training.contracts import LineBatch, VisualSequence
from pero_training.evaluation.evaluator import Prediction
from pero_training.models.attention import EncoderLayer, sinusoidal_positions
from pero_training.models.backbone import build_backbone
from pero_training.models.encoder_decoder import DecoderOutput, GeneratedLine, greedy_generate
from pero_training.models.sequence import build_encoder
from pero_training.text.tokenizer import CharTokenizer, LayoutKind


def attention_mask(lengths: torch.Tensor, prefix: int, text: int, bidirectional: bool) -> torch.Tensor:
    """Bool mask ``[B, 1, prefix + text, prefix + text]`` (True: may attend) for prefixes of ``lengths``
    context tokens padded to ``prefix``, followed by ``text`` tokens."""
    total = prefix + text
    positions = torch.arange(total, device=lengths.device)
    query, key = positions[:, None], positions[None, :]
    lengths = lengths.clamp(min=1)[:, None, None]  # a sample without context may attend to token 0
    key_is_prefix = key < prefix
    valid_prefix_key = key_is_prefix & (key < lengths)
    query_is_prefix = query < prefix
    prefix_rule = valid_prefix_key if bidirectional else valid_prefix_key & (key <= query)
    text_rule = valid_prefix_key | (~key_is_prefix & (key <= query))
    mask = torch.where(query_is_prefix, prefix_rule, text_rule)
    # Padded prefix queries attend to the first token only (their outputs are never used): no empty rows.
    padded = query_is_prefix & (query >= lengths)
    mask = torch.where(padded, key == 0, mask)
    return mask[:, None]


class DecoderOnlyModel(nn.Module):
    def __init__(self, config: ModelConfig, classes: int) -> None:
        super().__init__()
        if config.decoder is None:
            raise ValueError("a decoder-only model needs model.decoder")
        if classes < 3:
            raise ValueError("a decoder-only model needs at least one text class, boundary and padding")
        self.config = config
        self.classes = classes
        decoder = config.decoder
        self.dim = decoder.dim
        self.bidirectional = config.prefix_attention == "bidirectional"
        self.backbone = build_backbone(config.backbone)
        self.encoder = build_encoder(config.encoder, self.backbone.output_size)
        self.projection = nn.Linear(self.encoder.output_size, decoder.dim)
        self.embedding = nn.Embedding(classes, decoder.dim)
        self.types = nn.Parameter(torch.zeros(2, decoder.dim))  # prefix, text
        self.dropout = nn.Dropout(decoder.dropout)
        self.layers = nn.ModuleList(
            [
                EncoderLayer(decoder.dim, decoder.heads, decoder.ff, decoder.dropout)
                for _ in range(decoder.layers)
            ]
        )
        self.norm = nn.LayerNorm(decoder.dim)
        self.output = nn.Linear(decoder.dim, classes)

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
        """The visual prefix (projected to the stack's width) and its context lengths."""
        sequence: VisualSequence = self.encoder(self.backbone(images, context_widths))
        return VisualSequence(
            self.projection(sequence.features), sequence.lengths, sequence.stride, sequence.offset
        )

    def _inputs(self, memory: VisualSequence, tokens: torch.Tensor) -> torch.Tensor:
        """Embedded prefix and text ``[B, T + L, D]`` with positions and type vectors."""
        prefix, text = memory.features, self.embedding(tokens)
        length = tokens.shape[1]
        steps = prefix.shape[1]
        table = sinusoidal_positions(steps + length, self.dim, tokens.device).to(prefix.dtype)
        lengths = memory.lengths.to(tokens.device)
        text_positions = lengths[:, None] + torch.arange(length, device=tokens.device)[None, :]
        x = torch.cat(
            [prefix + table[:steps][None] + self.types[0], text + table[text_positions] + self.types[1]],
            dim=1,
        )
        output: torch.Tensor = self.dropout(x)
        return output

    def decode(self, memory: VisualSequence, tokens: torch.Tensor) -> torch.Tensor:
        """Logits ``[B, L, classes]`` of the text positions for text input ``tokens`` ``[B, L]`` (the whole
        sequence is recomputed; see :meth:`generate` for cached inference)."""
        x = self._inputs(memory, tokens)
        steps, length = memory.features.shape[1], tokens.shape[1]
        mask = attention_mask(memory.lengths.to(tokens.device), steps, length, self.bidirectional)
        for layer in self.layers:
            x = layer(x, mask)
        logits: torch.Tensor = self.output(self.norm(x[:, steps:]))
        return logits

    def forward(
        self, images: torch.Tensor, context_widths: torch.Tensor, tokens: torch.Tensor
    ) -> DecoderOutput:
        memory = self.encode(images, context_widths)
        return DecoderOutput(self.decode(memory, tokens), memory.lengths)

    # Cached inference ---------------------------------------------------------------------------------

    @staticmethod
    def _attend(
        layer: EncoderLayer,
        x: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        start: int,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """One block on new tokens ``x`` ``[B, S, D]``: their keys and values are written into the
        preallocated caches ``[B, heads, total, D / heads]`` at ``start``, and they attend to the cache up to
        ``start + S`` (a view, no copy) under ``mask``."""
        attention = layer.attention
        batch, steps, dim = x.shape
        heads = attention.heads
        normed = layer.attention_norm(x)
        query = attention.query(normed).view(batch, steps, heads, dim // heads).transpose(1, 2)
        key, value = (
            attention.key_value(normed)
            .view(batch, steps, 2, heads, dim // heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        end = start + steps
        keys[:, :, start:end] = key
        values[:, :, start:end] = value
        attended = nn.functional.scaled_dot_product_attention(
            query, keys[:, :, :end], values[:, :, :end], attn_mask=mask
        )
        x = x + attention.output(attended.transpose(1, 2).reshape(batch, steps, dim))
        output: torch.Tensor = x + layer.feed_forward(layer.feed_forward_norm(x))
        return output

    def generate(self, memory: VisualSequence, max_length: int) -> list[GeneratedLine]:
        """Greedy decoding from the boundary token with a key/value cache (eval mode). The caches and the
        position table are allocated once; a step reads no value back from the device except whether
        every line has ended."""
        boundary, pad = self.boundary, self.pad
        device = memory.features.device
        batch, steps = memory.features.shape[:2]
        lengths = memory.lengths.to(device)
        tokens = torch.full((batch, 1), boundary, dtype=torch.int64, device=device)
        x = self._inputs(memory, tokens)
        total = steps + max_length  # the prefix, the boundary and up to max_length - 1 more tokens
        layers = cast(list[EncoderLayer], list(self.layers))
        heads = int(layers[0].attention.heads) if layers else 1
        shape = (batch, heads, total, self.dim // heads)
        caches = [
            (x.new_empty(shape), x.new_empty(shape)) for _ in layers
        ]  # x has the compute dtype (autocast included)
        mask = attention_mask(lengths, steps, 1, self.bidirectional)
        for layer, (keys, values) in zip(layers, caches, strict=True):
            x = self._attend(layer, x, keys, values, 0, mask)
        last = x[:, -1:]
        table = sinusoidal_positions(total + 1, self.dim, device)
        key_positions = torch.arange(total, device=device)
        valid_prefix = key_positions[None, :] < lengths.clamp(min=1)[:, None]  # [B, total]
        done = lengths == 0
        empty = done.clone()
        log_probability = torch.zeros(batch, dtype=torch.float64, device=device)
        produced = torch.zeros(batch, dtype=torch.int64, device=device)
        for step in range(max_length):
            if bool(done.all()):
                break
            logits = self.output(self.norm(last))[:, -1].float()
            logits[:, pad] = float("-inf")
            best, token = logits.log_softmax(dim=-1).max(dim=-1)
            alive = ~done
            log_probability += torch.where(alive, best.double(), 0.0)
            produced += alive.long()
            done = done | (token == boundary)
            tokens = torch.cat([tokens, token[:, None]], dim=1)
            if step == max_length - 1:
                break
            # Text token step + 1 sits at position prefix length + step + 1 and attends to the line's
            # prefix and to all text so far (cache slots steps .. steps + step + 1).
            filled = steps + step + 2
            position = lengths + step + 1
            x = self.embedding(token)[:, None] + table[position].to(last.dtype)[:, None] + self.types[1]
            step_mask = (valid_prefix[:, :filled] | (key_positions[None, :filled] >= steps))[:, None, None, :]
            for layer, (keys, values) in zip(layers, caches, strict=True):
                x = self._attend(layer, x, keys, values, filled - 1, step_mask)
            last = x
        lines = []
        for row, count, total_log, ended, nothing in zip(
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
            ids = row[: row.index(boundary)] if boundary in row[:count] else row[:count]
            confidence = float(torch.tensor(total_log / max(count, 1)).exp())
            lines.append(GeneratedLine(tuple(ids), confidence, bool(ended)))
        return lines


class DecoderOnlyRecognizer:
    """A :class:`~pero_training.evaluation.Recognizer` for a decoder-only model: cached greedy decoding
    (``cache=False``: rerun the whole sequence every step), optionally under autocast with ``dtype``."""

    def __init__(
        self,
        model: DecoderOnlyModel,
        tokenizer: CharTokenizer,
        dtype: torch.dtype | None = None,
        max_length: int | None = None,
        cache: bool = True,
    ) -> None:
        if tokenizer.layout.kind is not LayoutKind.AUTOREGRESSIVE or tokenizer.layout.size != model.classes:
            raise ValueError(
                f"tokenizer with {tokenizer.layout.size} {tokenizer.layout.kind} classes does not match a "
                f"decoder-only model with {model.classes} classes"
            )
        assert model.config.decoder is not None
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.dtype = dtype
        self.max_length = max_length or model.config.decoder.max_length
        self.cache = cache
        self.unterminated = 0

    def __call__(self, batch: LineBatch) -> Sequence[Prediction]:
        device = batch.images.device
        autocast = torch.autocast(
            device.type, dtype=self.dtype or torch.float32, enabled=self.dtype is not None
        )
        with torch.no_grad(), autocast:
            memory = self.model.encode(batch.images, batch.context_widths().to(device))
            if self.cache:
                lines = self.model.generate(memory, self.max_length)
            else:
                lines = greedy_generate(
                    self.model.decode, memory, self.model.boundary, self.model.pad, self.max_length
                )
        self.unterminated += sum(not line.terminated for line in lines)
        return [Prediction(self.tokenizer.decode(line.ids), line.confidence) for line in lines]


def build_decoder_only_model(config: ModelConfig, tokenizer: CharTokenizer) -> DecoderOnlyModel:
    if tokenizer.layout.kind is not LayoutKind.AUTOREGRESSIVE:
        raise ValueError("a decoder-only model needs a tokenizer with the autoregressive layout")
    return DecoderOnlyModel(config, tokenizer.layout.size)
