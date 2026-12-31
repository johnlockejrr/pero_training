"""Image backbones: model-input line images ``[B, 3, H, W]`` → :class:`VisualSequence` ``[B, T, D]``.

A backbone downsamples anisotropically (rows faster than columns) and turns the remaining rows into one
feature vector per column position. Token ``t`` covers input columns ``[s·t, s·(t+1))`` for horizontal
stride ``s``, so it is centred at ``x = s·t + s/2`` and the context lengths follow from the samples'
context widths (:func:`~pero_training.contracts.tokens_within`).

The input is padded internally to a multiple of the stride, so every frame covers whole columns and
pooling never drops a partial one. Batch padding is masked: input columns and, after every convolution,
feature columns beyond a sample's context width (at that resolution, rounded up) are set to zero,
exactly what the convolutions' zero padding gives a line that is alone in its batch. A line's features
therefore do not depend on the other lines of its batch (in eval mode; batch normalization and dropout
in training mode do). Inputs whose width is a multiple of the stride and that need no padding are
processed exactly as by an unmasked network (PERO's). A sample with context width 0 has no valid frames.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from pero_training.config import BackboneConfig
from pero_training.contracts import VisualSequence, to_device, tokens_within


class VggBackbone(nn.Module):
    """VGG blocks (3×3 convolutions, activation, max pooling, dropout), optional batch normalization and
    the maximum over the remaining rows. With the default config this is the convolutional part of PERO's
    ``VGG_LSTM_B64_L17_S4_CB4``."""

    def __init__(self, config: BackboneConfig, in_channels: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = in_channels
        for block in config.blocks:
            for _ in range(block.convs):
                layers.append(nn.Conv2d(channels, block.channels, 3, padding=1))
                layers.append(
                    nn.ReLU(inplace=True) if block.activation == "relu" else nn.LeakyReLU(inplace=True)
                )
                channels = block.channels
            layers.append(nn.MaxPool2d(block.pool, block.pool))
            layers.append(nn.Dropout(config.dropout))
        if config.batch_norm:
            layers.append(nn.BatchNorm2d(channels))
        self.layers = nn.Sequential(*layers)
        self.output_size = channels
        self.stride = math.prod(block.pool[1] for block in config.blocks)
        self.row_factor = math.prod(block.pool[0] for block in config.blocks)

    @property
    def offset(self) -> float:
        return self.stride / 2

    def forward(self, images: torch.Tensor, context_widths: torch.Tensor) -> VisualSequence:
        if images.shape[2] < self.row_factor:
            raise ValueError(
                f"input height {images.shape[2]} is below the row downsampling {self.row_factor}"
            )
        # Pad the tensor to a multiple of the stride (at least one stride): pooling then never drops a
        # partial column, and a line computes the same columns alone as in a wider batch.
        width = max(-(-images.shape[3] // self.stride), 1) * self.stride
        if width != images.shape[3]:
            images = nn.functional.pad(images, (0, width - images.shape[3]))
        padded = bool((context_widths < width).any())  # usually a CPU tensor: no device sync
        widths = to_device(context_widths, images.device)

        def masked(x: torch.Tensor) -> torch.Tensor:
            columns = torch.arange(x.shape[3], device=x.device)
            return x * (columns[None, :] < widths[:, None]).to(x.dtype)[:, None, None, :]

        x = masked(images) if padded else images
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.MaxPool2d):
                widths = -(-widths // layer.kernel_size[1])  # type: ignore[index]
            elif isinstance(layer, nn.Conv2d) and padded:
                x = masked(x)
        features = x.amax(dim=2).transpose(1, 2)  # [B, T, D]
        lengths = tokens_within(context_widths.cpu(), self.stride, self.offset).clamp(max=features.shape[1])
        return VisualSequence(
            features,
            to_device(lengths, features.device),
            float(self.stride),
            self.offset,
            host_lengths=lengths,
        )


def build_backbone(config: BackboneConfig) -> VggBackbone:
    return VggBackbone(config)
