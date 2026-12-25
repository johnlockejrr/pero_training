"""Transformer building blocks: pre-norm self-attention encoder and autoregressive decoder.

Standalone: imports only torch and the standard library, because the PERO OCR export
(:mod:`pero_training.models.pero_network`) loads this file by path in the pero-ocr environment, where
pero_training is not installed. Every module is TorchScript-compatible (scripted by torch < 2.16), so the
exported engine runs exactly this code; keep it that way (tests/test_export.py scripts it).

Conventions:

* Sequences are batch-first ``[B, T, D]``. Visual tokens beyond a sample's context length are batch
  padding: attention never reads them (:func:`key_mask`), and their outputs are meaningless.
* Positions are sinusoidal (no learned table, so there is no maximum length) and added once to the
  inputs: visual token ``t`` and output token ``i`` get position ``t`` and ``i``.
* Attention uses :func:`torch.nn.functional.scaled_dot_product_attention`, which picks an efficient
  kernel where one is available.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def sinusoidal_positions(length: int, dim: int, device: torch.device) -> torch.Tensor:
    """Sine/cosine position table ``[length, dim]`` (float32): sines in the first half of the features,
    cosines in the second, frequencies from 1 to 1/10000 (a zero column pads odd ``dim``)."""
    half = dim // 2
    positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    exponents = torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)
    angles = positions * torch.exp(exponents * -math.log(10000.0))[None, :]
    table = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    return nn.functional.pad(table, (0, dim - 2 * half))


def key_mask(lengths: torch.Tensor, total: int) -> torch.Tensor:
    """Bool attention mask ``[B, 1, 1, total]``, True on the first ``lengths`` keys of each sample. A
    sample without keys may attend to its first one (its outputs are padding; this avoids NaNs)."""
    positions = torch.arange(total, device=lengths.device)
    valid = positions[None, :] < lengths.clamp(min=1)[:, None]
    return valid[:, None, None, :]


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.query = nn.Linear(dim, dim)
        self.key_value = nn.Linear(dim, 2 * dim)
        self.output = nn.Linear(dim, dim)

    def forward(
        self, x: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor | None, causal: bool
    ) -> torch.Tensor:
        """``x`` ``[B, L, D]`` attends to ``memory`` ``[B, T, D]``; ``mask`` (bool, True = may attend)
        broadcasts to ``[B, heads, L, T]``; ``causal`` lets position ``i`` see keys ``<= i`` only."""
        batch, length, dim = x.shape
        keys = memory.shape[1]
        head = dim // self.heads
        query = self.query(x).view(batch, length, self.heads, head).transpose(1, 2)
        key, value = (
            self.key_value(memory).view(batch, keys, 2, self.heads, head).permute(2, 0, 3, 1, 4).unbind(0)
        )
        dropout = self.dropout if self.training else 0.0
        attended = nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=dropout, is_causal=causal
        )
        output: torch.Tensor = self.output(attended.transpose(1, 2).reshape(batch, length, dim))
        return output


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.layers(x)
        return output


class EncoderLayer(nn.Module):
    """Pre-norm block: ``x + attention(norm(x))``, then ``x + feed_forward(norm(x))``."""

    def __init__(self, dim: int, heads: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = MultiHeadAttention(dim, heads, dropout)
        self.feed_forward_norm = nn.LayerNorm(dim)
        self.feed_forward = FeedForward(dim, hidden, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        normed = self.attention_norm(x)
        x = x + self.dropout(self.attention(normed, normed, mask, False))
        output: torch.Tensor = x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))
        return output


class DecoderLayer(nn.Module):
    """Pre-norm block: causal self-attention, cross-attention to the memory, feed-forward."""

    def __init__(self, dim: int, heads: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(dim)
        self.self_attention = MultiHeadAttention(dim, heads, dropout)
        self.cross_attention_norm = nn.LayerNorm(dim)
        self.cross_attention = MultiHeadAttention(dim, heads, dropout)
        self.feed_forward_norm = nn.LayerNorm(dim)
        self.feed_forward = FeedForward(dim, hidden, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        normed = self.self_attention_norm(x)
        x = x + self.dropout(self.self_attention(normed, normed, None, True))
        x = x + self.dropout(self.cross_attention(self.cross_attention_norm(x), memory, memory_mask, False))
        output: torch.Tensor = x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))
        return output


class TransformerEncoder(nn.Module):
    """Features ``[B, T, input_size]`` with context ``lengths`` ``[B]`` → ``[B, T, dim]``: projection,
    positions, dropout, ``layers`` encoder blocks over the context tokens, final layer norm."""

    def __init__(self, input_size: int, dim: int, heads: int, layers: int, hidden: int, dropout: float):
        super().__init__()
        self.dim = dim
        self.projection = nn.Linear(input_size, dim)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([EncoderLayer(dim, heads, hidden, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        total = features.shape[1]
        positions = sinusoidal_positions(total, self.dim, features.device).to(features.dtype)
        x = self.dropout(self.projection(features) + positions[None])
        mask = key_mask(lengths.to(features.device), total)
        for layer in self.layers:
            x = layer(x, mask)
        output: torch.Tensor = self.norm(x)
        return output


class TransformerDecoder(nn.Module):
    """Token IDs ``[B, L]`` and the encoder memory ``[B, T, memory_size]`` with context lengths ``[B]`` →
    logits ``[B, L, classes]``: position ``i`` predicts token ``i + 1`` from tokens ``<= i`` (teacher
    forcing in training, the prefix generated so far at inference)."""

    def __init__(
        self, classes: int, memory_size: int, dim: int, heads: int, layers: int, hidden: int, dropout: float
    ) -> None:
        super().__init__()
        self.dim = dim
        self.embedding = nn.Embedding(classes, dim)
        self.memory_projection: nn.Module = (
            nn.Linear(memory_size, dim) if memory_size != dim else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([DecoderLayer(dim, heads, hidden, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, classes)

    def forward(
        self, tokens: torch.Tensor, memory: torch.Tensor, memory_lengths: torch.Tensor
    ) -> torch.Tensor:
        length = tokens.shape[1]
        embedded = self.embedding(tokens)
        positions = sinusoidal_positions(length, self.dim, tokens.device).to(embedded.dtype)
        x = self.dropout(embedded + positions[None])
        memory = self.memory_projection(memory)
        mask = key_mask(memory_lengths.to(memory.device), memory.shape[1])
        for layer in self.layers:
            x = layer(x, memory, mask)
        logits: torch.Tensor = self.output(self.norm(x))
        return logits
