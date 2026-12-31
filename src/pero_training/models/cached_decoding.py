"""Fast greedy decoding for :class:`~pero_training.models.attention.TransformerDecoder` (encoder–decoder) and
:class:`~pero_training.models.decoder_only.DecoderOnlyModel`: a key/value cache and, on CUDA, the decoding
step replayed as a CUDA graph.

:func:`~pero_training.models.encoder_decoder.greedy_generate` runs the whole decoder over all tokens so far
at every step. :class:`CachedGreedyDecoder` instead runs one step per token:

* the cross-attention keys and values of the memory are computed once;
* each step appends its self-attention keys and values to a preallocated cache ``[B, heads, max_length,
  head]`` and attends to the filled slots (a mask over the whole cache keeps the shapes fixed);
* the greedy choice and the bookkeeping (log-probability, produced tokens, ``done``) are updated in
  place on device tensors, and the position is a device tensor too.

:class:`CachedDecoderOnly` does the same for a decoder-only stack: the visual prefix and the boundary token
are run once (their keys and values fill the start of the cache), then each step appends one text token.

So a step has fixed shapes and no host synchronization, and on CUDA it is captured once per batch as a
:class:`torch.cuda.CUDAGraph`. Replaying the graph launches all of its kernels at once: small decoders are
otherwise limited by the launch rate of the host, not by the GPU. Whether all lines have ended is checked
every ``check_every`` steps; steps after a line's end do not change its result.

Without a graph (on the CPU, or ``graphs=False``) fixed shapes gain nothing: each step attends only to the
filled cache slots and the end is checked after every step, as rerunning or a growing cache would do.

The results are those of ``greedy_generate`` (rerunning the whole sequence) up to floating-point rounding
(attention over a masked cache sums in another order). It lives apart from ``attention.py``, which must stay
TorchScript-compatible for the PERO export.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from pero_training.contracts import VisualSequence
from pero_training.models.attention import (
    DecoderLayer,
    EncoderLayer,
    MultiHeadAttention,
    TransformerDecoder,
    key_mask,
    sinusoidal_positions,
)
from pero_training.models.decoder_only import DecoderOnlyModel, attention_mask
from pero_training.models.encoder_decoder import GeneratedLine


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """``[B, L, D]`` → ``[B, heads, L, D / heads]``."""
    batch, length, dim = x.shape
    return x.view(batch, length, heads, dim // heads).transpose(1, 2)


class _GreedySteps:
    """The greedy bookkeeping, CUDA graph capture and decoding loop shared by the cached decoders. A subclass
    sets up its caches, calls :meth:`_start` and implements :meth:`_logits`: the logits ``[B, classes]``
    (FP32) of the next token after ``self.token`` at text position ``self.position``, which also writes the
    keys and values of ``self.token`` into the caches."""

    def _start(
        self,
        lengths: torch.Tensor,
        boundary: int,
        pad: int,
        max_length: int,
        graphs: bool,
        check_every: int,
    ) -> None:
        device = lengths.device
        batch = lengths.shape[0]
        self.boundary, self.pad, self.max_length, self.check_every = boundary, pad, max_length, check_every
        # The state, updated in place by every step.
        self.position = torch.zeros((), dtype=torch.int64, device=device)
        self.token = torch.full((batch,), boundary, dtype=torch.int64, device=device)
        self.tokens = torch.full((batch, max(max_length, 1)), pad, dtype=torch.int64, device=device)
        self.empty = lengths == 0
        self.done = self.empty.clone()
        self.log_probability = torch.zeros(batch, dtype=torch.float64, device=device)
        self.produced = torch.zeros(batch, dtype=torch.int64, device=device)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.slots: int | None = None  # cache slots a step attends to; None: all (fixed shapes for graphs)
        # A batch of empty lines decodes nothing: capturing would cost more than the whole batch.
        if graphs and device.type == "cuda" and max_length > 0 and not bool(self.empty.all()):
            self._capture()

    def _logits(self) -> torch.Tensor:
        raise NotImplementedError

    def _filled(self, step: int) -> int:
        """The cache slots filled once step ``step`` (from 0) has written its token."""
        raise NotImplementedError

    def _reset(self) -> None:
        self.position.zero_()
        self.token.fill_(self.boundary)
        self.tokens.fill_(self.pad)
        self.done.copy_(self.empty)
        self.log_probability.zero_()
        self.produced.zero_()

    def _step(self) -> None:
        logits = self._logits()
        logits[:, self.pad] = float("-inf")
        best, token = logits.log_softmax(dim=-1).max(dim=-1)
        alive = ~self.done
        self.log_probability += torch.where(alive, best.double(), 0.0)
        self.produced += alive.long()
        self.done |= token == self.boundary
        self.tokens.index_copy_(1, self.position.view(1), token[:, None])
        self.token.copy_(token)
        self.position += 1

    def _capture(self) -> None:
        stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            # Warm up (lazy initialization of kernels and workspaces), within the buffers of max_length steps.
            for _ in range(min(2, self.max_length)):
                self._step()
        torch.cuda.current_stream().wait_stream(stream)
        self._reset()
        self.graph = torch.cuda.CUDAGraph()
        # thread_local: CUDA calls of other threads (e.g. a data loader's pin-memory thread) are allowed.
        with torch.no_grad(), torch.cuda.graph(self.graph, capture_error_mode="thread_local"):
            self._step()
        self._reset()  # capturing does not run the step, but keep the state explicit

    def run(self) -> list[GeneratedLine]:
        with torch.no_grad():
            for step in range(self.max_length):
                check = self.check_every if self.graph is not None else 1
                if step % check == 0 and bool(self.done.all()):
                    break
                if self.graph is not None:
                    self.graph.replay()
                else:
                    self.slots = self._filled(step)
                    self._step()
            self.slots = None
        return self._lines()

    def _lines(self) -> list[GeneratedLine]:
        lines = []
        for row, steps, total, ended, nothing in zip(
            self.tokens.tolist(),
            self.produced.tolist(),
            self.log_probability.tolist(),
            self.done.tolist(),
            self.empty.tolist(),
            strict=True,
        ):
            if nothing:
                lines.append(GeneratedLine((), 1.0, True))
                continue
            ids = row[: row.index(self.boundary)] if self.boundary in row[:steps] else row[:steps]
            confidence = float(torch.tensor(total / max(steps, 1)).exp())
            lines.append(GeneratedLine(tuple(ids), confidence, bool(ended)))
        return lines


def _compute_dtype(device: torch.device, fallback: torch.dtype) -> torch.dtype:
    autocast = torch.is_autocast_enabled(device.type)
    return torch.get_autocast_dtype(device.type) if autocast else fallback


def _attend(
    module: MultiHeadAttention,
    heads: int,
    x: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    query = _heads(module.query(x), heads)
    attended = nn.functional.scaled_dot_product_attention(query, keys, values, attn_mask=mask)
    batch, _, length, _ = attended.shape
    output: torch.Tensor = module.output(attended.transpose(1, 2).reshape(batch, length, -1))
    return output


class CachedGreedyDecoder(_GreedySteps):
    """Greedy decoding of ``memory`` ``[B, T, memory_size]`` (context ``lengths`` ``[B]``) with
    ``decoder`` in eval mode, up to ``max_length`` tokens. Create and :meth:`run` it in the autocast
    context the model runs in. ``graphs``: replay the step as a CUDA graph (CUDA only)."""

    def __init__(
        self,
        decoder: TransformerDecoder,
        memory: torch.Tensor,
        lengths: torch.Tensor,
        boundary: int,
        pad: int,
        max_length: int,
        graphs: bool = True,
        check_every: int = 8,
    ) -> None:
        if decoder.training:
            raise ValueError("cached decoding needs the decoder in eval mode")
        self.decoder = decoder
        device = memory.device
        batch = memory.shape[0]
        lengths = lengths.to(device)
        layers = cast(list[DecoderLayer], list(decoder.layers))
        self.layers = layers
        self.heads = layers[0].self_attention.heads if layers else 1
        dim = decoder.dim
        dtype = _compute_dtype(device, memory.dtype)
        with torch.no_grad():
            projected = decoder.memory_projection(memory)
            self.cross: list[tuple[torch.Tensor, torch.Tensor]] = []
            for layer in layers:
                attention = layer.cross_attention
                keys_values = attention.key_value(projected)
                keys, values = keys_values.chunk(2, dim=-1)
                self.cross.append((_heads(keys, self.heads), _heads(values, self.heads)))
        self.memory_mask = key_mask(lengths, memory.shape[1])
        head = dim // self.heads
        shape = (batch, self.heads, max(max_length, 1), head)
        self.caches = [
            (torch.zeros(shape, dtype=dtype, device=device), torch.zeros(shape, dtype=dtype, device=device))
            for _ in layers
        ]
        self.table = sinusoidal_positions(max(max_length, 1), dim, device)
        self.key_positions = torch.arange(max(max_length, 1), device=device)
        self._start(lengths, boundary, pad, max_length, graphs, check_every)

    def _filled(self, step: int) -> int:
        return step + 1

    def _logits(self) -> torch.Tensor:
        decoder = self.decoder
        at = self.position.view(1)
        embedded = decoder.embedding(self.token)[:, None]
        x = embedded + self.table.index_select(0, at).to(embedded.dtype)[None]
        end = self.slots
        self_mask = (self.key_positions[:end] <= self.position)[None, None, None, :]
        for layer, (keys, values), (cross_keys, cross_values) in zip(
            self.layers, self.caches, self.cross, strict=True
        ):
            normed = layer.self_attention_norm(x)
            attention = layer.self_attention
            new_keys, new_values = attention.key_value(normed).chunk(2, dim=-1)
            keys.index_copy_(2, at, _heads(new_keys, self.heads).to(keys.dtype))
            values.index_copy_(2, at, _heads(new_values, self.heads).to(values.dtype))
            x = x + _attend(attention, self.heads, normed, keys[:, :, :end], values[:, :, :end], self_mask)
            normed = layer.cross_attention_norm(x)
            x = x + _attend(
                layer.cross_attention, self.heads, normed, cross_keys, cross_values, self.memory_mask
            )
            x = x + layer.feed_forward(layer.feed_forward_norm(x))
        logits: torch.Tensor = decoder.output(decoder.norm(x))[:, 0].float()
        return logits


class CachedDecoderOnly(_GreedySteps):
    """Greedy decoding of a decoder-only ``model`` (eval mode) from its visual prefix ``memory``, up to
    ``max_length`` tokens. Create and :meth:`run` it in the autocast context the model runs in.

    The prefix and the boundary token are run first (variable shapes, once per batch); they fill cache
    slots ``0 .. T``. Text token ``k`` (``k`` = 1, 2, …) then takes slot ``T + k`` and sequence position
    ``lengths + k``, and attends to the line's context prefix and to the text so far."""

    def __init__(
        self,
        model: DecoderOnlyModel,
        memory: VisualSequence,
        max_length: int,
        graphs: bool = True,
        check_every: int = 8,
    ) -> None:
        if model.training:
            raise ValueError("cached decoding needs the model in eval mode")
        self.model = model
        device = memory.features.device
        batch, steps = memory.features.shape[:2]
        self.steps = steps
        lengths = memory.lengths.to(device)
        layers = cast(list[EncoderLayer], list(model.layers))
        self.layers = layers
        self.heads = int(layers[0].attention.heads) if layers else 1
        dim = model.dim
        total = steps + 1 + max(max_length, 1)  # the prefix, the boundary and the text tokens
        boundary = torch.full((batch, 1), model.boundary, dtype=torch.int64, device=device)
        with torch.no_grad():
            x = model._inputs(memory, boundary)
            dtype = _compute_dtype(device, x.dtype)
            shape = (batch, self.heads, total, dim // self.heads)
            self.caches = [
                (
                    torch.zeros(shape, dtype=dtype, device=device),
                    torch.zeros(shape, dtype=dtype, device=device),
                )
                for _ in layers
            ]
            mask = attention_mask(lengths, steps, 1, model.bidirectional)
            for layer, (keys, values) in zip(layers, self.caches, strict=True):
                x = self._block(
                    layer, x, keys, values, torch.arange(steps + 1, device=device), mask, steps + 1
                )
        # The hidden state of the latest token; the first step reads the boundary's.
        self.first = x[:, -1:].clone()
        self.last = self.first.clone()
        self.table = sinusoidal_positions(total + 1, dim, device)
        self.key_positions = torch.arange(total, device=device)
        self.prefix_mask = self.key_positions[None, :] < lengths.clamp(min=1)[:, None]  # [B, total]
        self.lengths = lengths
        self._start(lengths, model.boundary, model.pad, max_length, graphs, check_every)

    def _block(
        self,
        layer: EncoderLayer,
        x: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        slots: torch.Tensor,
        mask: torch.Tensor,
        end: int | None = None,
    ) -> torch.Tensor:
        """One block on new tokens ``x`` ``[B, S, D]``: their keys and values are written into the caches at
        ``slots`` ``[S]``, then they attend under ``mask`` to cache slots ``[0, end)`` (``None``: the whole
        cache, as the fixed-shape step does)."""
        attention = layer.attention
        normed = layer.attention_norm(x)
        new_keys, new_values = attention.key_value(normed).chunk(2, dim=-1)
        keys.index_copy_(2, slots, _heads(new_keys, self.heads).to(keys.dtype))
        values.index_copy_(2, slots, _heads(new_values, self.heads).to(values.dtype))
        x = x + _attend(attention, self.heads, normed, keys[:, :, :end], values[:, :, :end], mask)
        output: torch.Tensor = x + layer.feed_forward(layer.feed_forward_norm(x))
        return output

    def _reset(self) -> None:
        super()._reset()
        self.last.copy_(self.first)

    def _filled(self, step: int) -> int:
        # The step chooses text token step + 1 and runs it in slot T + step + 1 (after prefix and boundary).
        return self.steps + step + 2

    def _logits(self) -> torch.Tensor:
        model = self.model
        logits: torch.Tensor = model.output(model.norm(self.last))[:, -1].float()
        return logits

    def _step(self) -> None:
        super()._step()  # chooses self.token (text token k = position) from self.last
        # Run the chosen token, so that the next step reads its hidden state. The last step's run is unused.
        model = self.model
        slot = self.steps + self.position  # T + k
        x = model.embedding(self.token)[:, None]
        position = self.lengths + self.position
        x = x + self.table.index_select(0, position).to(x.dtype)[:, None] + model.types[1]
        filled = (self.key_positions >= self.steps) & (self.key_positions <= slot)
        end = self.slots
        mask = (self.prefix_mask | filled[None, :])[:, None, None, :end]
        for layer, (keys, values) in zip(self.layers, self.caches, strict=True):
            x = self._block(layer, x, keys, values, slot.view(1), mask, end)
        self.last.copy_(x)
