"""Fast greedy decoding for :class:`~pero_training.models.attention.TransformerDecoder`: a key/value cache
and, on CUDA, the decoding step replayed as a CUDA graph.

:func:`~pero_training.models.encoder_decoder.greedy_generate` runs the whole decoder over all tokens so far
at every step. :class:`CachedGreedyDecoder` instead runs one step per token:

* the cross-attention keys and values of the memory are computed once;
* each step appends its self-attention keys and values to a preallocated cache ``[B, heads, max_length,
  head]`` and attends to the filled slots (a mask over the whole cache keeps the shapes fixed);
* the greedy choice and the bookkeeping (log-probability, produced tokens, ``done``) are updated in
  place on device tensors, and the position is a device tensor too.

So a step has fixed shapes and no host synchronization, and on CUDA it is captured once per batch as a
:class:`torch.cuda.CUDAGraph`. Replaying the graph launches all of its kernels at once: small decoders are
otherwise limited by the launch rate of the host, not by the GPU. Whether all lines have ended is checked
every ``check_every`` steps; steps after a line's end do not change its result.

The results are those of ``greedy_generate`` up to floating-point rounding (attention over a masked
cache sums in another order). It lives apart from ``attention.py``, which must stay TorchScript-compatible
for the PERO export.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from pero_training.models.attention import (
    DecoderLayer,
    MultiHeadAttention,
    TransformerDecoder,
    key_mask,
    sinusoidal_positions,
)
from pero_training.models.encoder_decoder import GeneratedLine


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """``[B, L, D]`` → ``[B, heads, L, D / heads]``."""
    batch, length, dim = x.shape
    return x.view(batch, length, heads, dim // heads).transpose(1, 2)


class CachedGreedyDecoder:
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
        self.decoder, self.boundary, self.pad, self.max_length = decoder, boundary, pad, max_length
        self.check_every = check_every
        device = memory.device
        batch = memory.shape[0]
        lengths = lengths.to(device)
        layers = cast(list[DecoderLayer], list(decoder.layers))
        self.layers = layers
        self.heads = layers[0].self_attention.heads if layers else 1
        dim = decoder.dim
        autocast = torch.is_autocast_enabled(device.type)
        dtype = torch.get_autocast_dtype(device.type) if autocast else memory.dtype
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
        # The state, updated in place by every step.
        self.position = torch.zeros((), dtype=torch.int64, device=device)
        self.token = torch.full((batch,), boundary, dtype=torch.int64, device=device)
        self.tokens = torch.full((batch, max(max_length, 1)), pad, dtype=torch.int64, device=device)
        self.empty = lengths == 0
        self.done = self.empty.clone()
        self.log_probability = torch.zeros(batch, dtype=torch.float64, device=device)
        self.produced = torch.zeros(batch, dtype=torch.int64, device=device)
        self.graph: torch.cuda.CUDAGraph | None = None
        if graphs and device.type == "cuda" and max_length > 0:
            self._capture()

    def _reset(self) -> None:
        self.position.zero_()
        self.token.fill_(self.boundary)
        self.tokens.fill_(self.pad)
        self.done.copy_(self.empty)
        self.log_probability.zero_()
        self.produced.zero_()

    def _attend(
        self,
        module: MultiHeadAttention,
        x: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        query = _heads(module.query(x), self.heads)
        attended = nn.functional.scaled_dot_product_attention(query, keys, values, attn_mask=mask)
        batch, _, length, _ = attended.shape
        output: torch.Tensor = module.output(attended.transpose(1, 2).reshape(batch, length, -1))
        return output

    def _step(self) -> None:
        decoder = self.decoder
        at = self.position.view(1)
        embedded = decoder.embedding(self.token)[:, None]
        x = embedded + self.table.index_select(0, at).to(embedded.dtype)[None]
        self_mask = (self.key_positions <= self.position)[None, None, None, :]
        for layer, (keys, values), (cross_keys, cross_values) in zip(
            self.layers, self.caches, self.cross, strict=True
        ):
            normed = layer.self_attention_norm(x)
            attention = layer.self_attention
            new_keys, new_values = attention.key_value(normed).chunk(2, dim=-1)
            keys.index_copy_(2, at, _heads(new_keys, self.heads).to(keys.dtype))
            values.index_copy_(2, at, _heads(new_values, self.heads).to(values.dtype))
            x = x + self._attend(attention, normed, keys, values, self_mask)
            normed = layer.cross_attention_norm(x)
            x = x + self._attend(layer.cross_attention, normed, cross_keys, cross_values, self.memory_mask)
            x = x + layer.feed_forward(layer.feed_forward_norm(x))
        logits = decoder.output(decoder.norm(x))[:, 0].float()
        logits[:, self.pad] = float("-inf")
        best, token = logits.log_softmax(dim=-1).max(dim=-1)
        alive = ~self.done
        self.log_probability += torch.where(alive, best.double(), 0.0)
        self.produced += alive.long()
        self.done |= token == self.boundary
        self.tokens.index_copy_(1, at, token[:, None])
        self.token.copy_(token)
        self.position += 1

    def _capture(self) -> None:
        stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(2):  # warm up (lazy initialization of kernels and workspaces)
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
                if step % self.check_every == 0 and bool(self.done.all()):
                    break
                if self.graph is not None:
                    self.graph.replay()
                else:
                    self._step()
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
