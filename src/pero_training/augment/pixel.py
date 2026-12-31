"""Pixel-level augmentation of model-input batches on the training device, and the conversion of loaded
``uint8`` batches to model input.

Batches travel from the loader workers as ``uint8`` and become float on the device
(:func:`model_input`). :class:`PixelAugmenter` then applies, each with its own probability per sample and
in this order: low resolution (downscale and upscale, factors in steps of 0.05), Gaussian blur, motion
blur, contrast, brightness, gamma, per-channel tint and Gaussian noise (blur filters from kornia). JPEG
compression is applied in the loader workers (`pero_training.augment.record`).

Batch padding is filled with each line's last column before filtering, so blur does not smear
black padding into the line end; contrast uses the mean of the line's own pixels; padding is zero again
afterwards. Strength parameters are drawn from a CPU generator and noise from a device generator, both
seeded from the batch (:func:`batch_seed`), so results do not depend on the number of loader workers.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d, motion_blur

from pero_training.config import PixelAugmentation, PixelOperation
from pero_training.contracts import LineBatch, to_device
from pero_training.data.batching import batch_seed


class PixelAugmenter:
    """Applies :class:`~pero_training.config.PixelAugmentation` to float ``[B, 3, H, W]`` batches in [0, 1];
    see the module docstring."""

    def __init__(self, config: PixelAugmentation) -> None:
        self.config = config

    def __call__(self, images: torch.Tensor, widths: torch.Tensor, seed: int) -> torch.Tensor:
        """Augment ``images`` whose samples have ``widths`` valid columns (CPU int64 ``[B]``)."""
        batch, _, height, width = images.shape
        device = images.device
        params = torch.Generator().manual_seed(seed)
        noise_generator = torch.Generator(device=device).manual_seed(seed)
        widths = widths.clamp(1, width)
        columns = torch.arange(width)
        valid = to_device(columns[None, :] < widths[:, None], device)[:, None, None, :]
        # Before each filter, the padding is filled with each line's current last column, so filters see
        # neither black padding nor the filtered padding of an earlier filter.
        source = to_device(torch.minimum(columns[None, :], widths[:, None] - 1), device)
        source = source[:, None, None, :].expand(batch, 3, height, width)

        def refill(images: torch.Tensor) -> torch.Tensor:
            return images.gather(3, source)

        x = refill(images)

        def draw(operation: PixelOperation) -> tuple[torch.Tensor, torch.Tensor]:
            chosen = torch.rand(batch, generator=params) < operation.probability
            low, high = operation.range
            return chosen, low + torch.rand(batch, generator=params) * (high - low)

        c = self.config
        chosen, factor = draw(c.low_resolution)
        factor = (factor * 20).round() / 20  # a few buckets, each resampled in one call
        for value in torch.unique(factor[chosen]).tolist():
            selected = to_device((chosen & (factor == value)).nonzero().flatten(), device)
            size = (max(2, round(height * value)), max(2, round(width * value)))
            small = F.interpolate(x[selected], size=size, mode="area")
            x[selected] = F.interpolate(small, size=(height, width), mode="bilinear", align_corners=False)

        chosen, sigma = draw(c.blur)
        if chosen.any():
            x = refill(x)
            selected = to_device(chosen.nonzero().flatten(), device)
            sigmas = sigma[chosen].clamp(min=0.05)
            radius = int(np.ceil(3 * float(sigmas.max())))
            x[selected] = gaussian_blur2d(
                x[selected],
                2 * radius + 1,
                to_device(sigmas[:, None].repeat(1, 2), device),
                border_type="replicate",
            )

        chosen, kernel = draw(c.motion_blur)
        angle = torch.rand(batch, generator=params) * 180.0
        direction = torch.rand(batch, generator=params) * 2.0 - 1.0
        sizes = (kernel.round().long() // 2) * 2 + 1
        if chosen.any():
            x = refill(x)
        for kernel_size in torch.unique(sizes[chosen]).tolist():
            group = chosen & (sizes == kernel_size)
            if kernel_size < 3 or not group.any():
                continue
            selected = to_device(group.nonzero().flatten(), device)
            x[selected] = motion_blur(
                x[selected],
                int(kernel_size),
                to_device(angle[group], device),
                to_device(direction[group], device),
                "replicate",
            )

        def per_sample(chosen: torch.Tensor, values: torch.Tensor, neutral: float) -> torch.Tensor:
            return to_device(torch.where(chosen, values, torch.full_like(values, neutral)), device)[
                :, None, None, None
            ]

        chosen, contrast = draw(c.contrast)
        if chosen.any():
            pixels = to_device(widths.to(x.dtype), device)[:, None, None, None] * (3 * height)
            mean = (x * valid).sum(dim=(1, 2, 3), keepdim=True) / pixels
            x = (x - mean) * per_sample(chosen, contrast, 1.0) + mean
        chosen, brightness = draw(c.brightness)
        x = x + per_sample(chosen, brightness, 0.0)
        chosen, gamma = draw(c.gamma)
        x = x.clamp(0.0, 1.0)
        if chosen.any():
            x = x.clamp(min=1e-6) ** per_sample(chosen, gamma, 1.0)
        chosen, _ = draw(c.tint)
        low, high = c.tint.range
        gains = low + torch.rand(batch, 3, generator=params) * (high - low)
        gains = to_device(torch.where(chosen[:, None], gains, torch.ones_like(gains)), device)
        x = x * gains[:, :, None, None]
        chosen, std = draw(c.noise)
        if chosen.any():
            noise = torch.randn(x.shape, generator=noise_generator, device=device, dtype=x.dtype)
            x = x + noise * per_sample(chosen, std, 0.0)
        x = x.clamp(0.0, 1.0)

        return x * valid


def model_input(
    batch: LineBatch,
    device: torch.device | str,
    augmenter: PixelAugmenter | None = None,
    non_blocking: bool = True,
) -> LineBatch:
    """Move a loaded batch to ``device`` and convert ``uint8`` images to float in [0, 1] there; then
    apply ``augmenter`` (training only), seeded with ``batch.seed`` (set by the collator)."""
    images = batch.images.to(device, non_blocking=non_blocking)
    if images.dtype == torch.uint8:
        images = images.float().div_(255.0)
    if augmenter is not None:
        seed = batch.seed if batch.seed is not None else batch_seed(0, batch.sample_ids, stream=1)
        images = augmenter(images, batch.context_widths(), seed)
    return dataclasses.replace(batch, images=images)
