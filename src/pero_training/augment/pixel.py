"""Pixel-level augmentation of model-input batches on the training device, and the conversion of loaded
``uint8`` batches to model input.

Batches travel from the loader workers as ``uint8`` and become float on the device
(:func:`model_input`). :class:`PixelAugmenter` then applies, each with its own probability per sample and
in this order: low resolution (downscale and upscale, factors in steps of 0.05), Gaussian blur, motion
blur, stroke width, contrast, brightness, gamma, per-channel tint, saturation, grayscale, shading,
binarization, quantization, inversion, Gaussian noise and speckle (blur filters from kornia). JPEG
compression is applied in the loader workers (`pero_training.augment.record`).

Batch padding is filled with each line's last column before filtering, so blur does not smear
black padding into the line end; contrast uses the mean of the line's own pixels; padding is zero again
afterwards. Binarization and quantization place their levels between the background and ink levels of
the sample's content columns (without the gaps of a window).

Strength parameters are drawn from a CPU generator and noise from a device generator, both seeded from the
batch (:func:`batch_seed`), so results do not depend on the number of loader workers.
Stroke width, saturation, grayscale, shading, binarization, quantization, inversion and speckle draw from
generators of their own, so enabling them leaves the draws of the other operations unchanged.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d, motion_blur

from pero_training.config import PixelAugmentation, PixelOperation
from pero_training.contracts import LineBatch, to_device
from pero_training.data.batching import batch_seed

#: Binarization and quantization leave a sample unchanged when its background and ink levels differ by
#: less than this (about 10 grey levels): there is too little ink to place a threshold.
MIN_LEVEL_SPAN = 0.04


class PixelAugmenter:
    """Applies :class:`~pero_training.config.PixelAugmentation` to float ``[B, 3, H, W]`` batches in [0, 1];
    see the module docstring."""

    def __init__(self, config: PixelAugmentation) -> None:
        self.config = config

    def __call__(
        self,
        images: torch.Tensor,
        widths: torch.Tensor,
        seed: int,
        content: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Augment ``images`` whose samples have ``widths`` valid columns (CPU int64 ``[B]``). ``content``
        gives a bool ``[B, W]`` mask of the columns with line content
        (:meth:`~pero_training.contracts.LineBatch.content_mask`), called only when binarization or
        quantization needs it: they take a sample's levels from these columns, not from the gaps of a
        window. Without it, all valid columns count."""
        batch, _, height, width = images.shape
        device = images.device
        params = torch.Generator().manual_seed(seed)
        noise_generator = torch.Generator(device=device).manual_seed(seed)
        extra_seed = (seed * 0x9E3779B1 + 0x5EED) % 2**63
        extra = torch.Generator().manual_seed(extra_seed)
        extra_noise = torch.Generator(device=device).manual_seed(extra_seed)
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

        def draw(
            operation: PixelOperation, generator: torch.Generator = params
        ) -> tuple[torch.Tensor, torch.Tensor]:
            chosen = torch.rand(batch, generator=generator) < operation.probability
            low, high = operation.range
            return chosen, low + torch.rand(batch, generator=generator) * (high - low)

        def rows(chosen: torch.Tensor) -> torch.Tensor:
            return to_device(chosen.nonzero().flatten(), device)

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

        chosen, strength = draw(c.stroke, extra)
        if chosen.any():
            # Grey-level dilation of the ink (minimum filter) makes strokes bolder, erosion (maximum filter)
            # thinner; blending with the original by |strength| gives sub-pixel changes.
            x = refill(x)
            selected = rows(chosen)
            part = F.pad(x[selected], (1, 1, 1, 1), mode="replicate")
            bolder, thinner = -F.max_pool2d(-part, 3, stride=1), F.max_pool2d(part, 3, stride=1)
            amount = to_device(strength[chosen], device)[:, None, None, None]
            filtered = torch.where(amount > 0, bolder, thinner)
            x[selected] = x[selected] + amount.abs() * (filtered - x[selected])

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

        def gray(images: torch.Tensor) -> torch.Tensor:
            return images.mean(dim=1, keepdim=True)  # the channel mean: independent of BGR or RGB order

        chosen, factor = draw(c.saturation, extra)
        if chosen.any():
            mean = gray(x)
            x = mean + (x - mean) * per_sample(chosen, factor, 1.0)
        chosen, amount = draw(c.grayscale, extra)
        if chosen.any():
            mean = gray(x)
            x = x + (mean - x) * per_sample(chosen, amount, 0.0)
        chosen, depth = draw(c.shading, extra)
        angle = torch.rand(batch, generator=extra) * (2 * np.pi)
        if chosen.any():
            # A linear illumination ramp in a random direction of the line's normalized coordinates, from 1
            # at its brightest corner to 1 - depth at the darkest.
            u = to_device(columns[None, :] / (widths[:, None] - 1).clamp(min=1), device)  # [B, W]
            v = torch.linspace(0.0, 1.0, height, device=device)  # [H]
            cos, sin = torch.cos(angle), torch.sin(angle)
            offset = torch.minimum(cos, torch.zeros(())) + torch.minimum(sin, torch.zeros(()))
            span = cos.abs() + sin.abs()
            ramp = (
                to_device(cos, device)[:, None, None] * u[:, None, :]
                + to_device(sin, device)[:, None, None] * v[None, :, None]
                - to_device(offset, device)[:, None, None]
            ) / to_device(span, device)[:, None, None]
            x = x * (1.0 - per_sample(chosen, depth, 0.0) * ramp.clamp(0.0, 1.0)[:, None])

        quantiles: torch.Tensor | None = None
        content_mask: torch.Tensor | None = None

        def levels(row: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """The background and ink levels of a sample (5th and 95th percentiles of the grey values of its
            content columns), and whether they are too close for a threshold (a line with almost no ink,
            such as a dash). Index tensors are prepared on the CPU, so the host does not wait."""
            nonlocal quantiles, content_mask
            if quantiles is None:
                quantiles = to_device(torch.tensor([0.05, 0.95]), device)
                content_mask = None if content is None else content().cpu()[:, :width]
            used = columns < widths[row]
            if content_mask is not None and (content_mask[row] & used).any():
                used = content_mask[row] & used
            selected = to_device(used.nonzero().flatten(), device)
            level = gray(x[row : row + 1])[0, 0].index_select(1, selected).flatten().float()
            low_level, high_level = torch.quantile(level, quantiles)
            flat = high_level - low_level < MIN_LEVEL_SPAN
            return low_level, torch.maximum(high_level, low_level + 1 / 255), flat

        chosen, threshold = draw(c.binarize, extra)
        if chosen.any():
            # A bitonal scan: the threshold lies between the line's background and ink levels.
            x = x.clamp(0.0, 1.0)
            for row in chosen.nonzero().flatten().tolist():
                low_level, high_level, flat = levels(row)
                cut = low_level + float(threshold[row]) * (high_level - low_level)
                bitonal = (gray(x[row : row + 1])[0] > cut).to(x.dtype).expand(3, -1, -1)
                x[row] = torch.where(flat, x[row], bitonal)

        def mask(chosen: torch.Tensor) -> torch.Tensor:
            return to_device(chosen, device)[:, None, None, None]

        chosen, count = draw(c.quantize, extra)
        if chosen.any():
            # Few levels spread between the line's background and ink levels (as after automatic levels),
            # so that the text survives also on a line of low contrast.
            x = x.clamp(0.0, 1.0)
            for row in chosen.nonzero().flatten().tolist():
                low_level, high_level, flat = levels(row)
                steps = round(float(count[row])) - 1
                scaled = ((x[row] - low_level) / (high_level - low_level)).clamp(0.0, 1.0)
                levelled = low_level + torch.round(scaled * steps) / steps * (high_level - low_level)
                x[row] = torch.where(flat, x[row], levelled)
        chosen, _ = draw(c.invert, extra)
        if chosen.any():
            x = torch.where(mask(chosen), 1.0 - x.clamp(0.0, 1.0), x)
        chosen, std = draw(c.noise)
        if chosen.any():
            noise = torch.randn(x.shape, generator=noise_generator, device=device, dtype=x.dtype)
            x = x + noise * per_sample(chosen, std, 0.0)
        chosen, fraction = draw(c.speckle, extra)
        if chosen.any():
            # Salt and pepper: dots of white or black, the same in all channels.
            shape = (batch, 1, height, width)
            hit = torch.rand(shape, generator=extra_noise, device=device) < per_sample(chosen, fraction, 0.0)
            white = torch.rand(shape, generator=extra_noise, device=device) < 0.5
            x = torch.where(hit, white.to(x.dtype), x)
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
        images = augmenter(images, batch.context_widths(), seed, batch.content_mask)
    return dataclasses.replace(batch, images=images)
