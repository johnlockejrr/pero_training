"""Visual check of augmentation: a collage with, for each line, its un-augmented model input followed by
augmented variants, each row next to the line's transcription (``pero-training data augment-preview``).

Rows go through the training path: geometry and JPEG in :class:`LineCollator`, then
:func:`model_input` with pixel augmentation on the chosen device.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pero_training.augment.pixel import PixelAugmenter, model_input
from pero_training.augment.record import RecordAugmenter
from pero_training.config import Config
from pero_training.contracts import LineRecord
from pero_training.data.batching import LineCollator

#: Fonts tried in order when none is given; Free* fonts also draw combining marks such as U+0364.
FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

_PLAIN_MARK = (0, 160, 0)  # BGR colour of the bar that marks un-augmented rows
_TEXT_COLOUR = (160, 20, 20)  # RGB


def load_font(size: int, path: str | Path | None = None) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in [path] if path else FONT_CANDIDATES:
        if candidate and Path(candidate).exists():
            return ImageFont.truetype(str(candidate), size)
    if path:
        raise FileNotFoundError(f"font {path} not found")
    return ImageFont.load_default(size)


def _to_bgr(images: torch.Tensor, widths: Sequence[int], channel_order: str) -> list[np.ndarray]:
    array = (images.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    if channel_order == "rgb":
        array = array[..., ::-1]
    return [np.ascontiguousarray(array[i, :, :w]) for i, w in enumerate(widths)]


def augmented_rows(
    record: LineRecord, config: Config, variants: int, seed: int, device: torch.device | str
) -> list[np.ndarray]:
    """The plain model input of ``record`` followed by ``variants`` augmented ones (BGR uint8)."""
    preprocessing = config.preprocessing
    plain = LineCollator(preprocessing.line_height, preprocessing.channel_order)([record])
    plain = model_input(plain, device)
    collate = LineCollator(
        preprocessing.line_height,
        preprocessing.channel_order,
        augment=RecordAugmenter(config.augmentation),
        seed=seed,
    )
    batch = collate([record] * variants)
    augmenter = PixelAugmenter(config.augmentation.pixel)
    batch = model_input(batch, device, augmenter, seed=seed)
    order = preprocessing.channel_order
    rows = _to_bgr(plain.images, plain.context_widths().tolist(), order)
    return rows + _to_bgr(batch.images, batch.context_widths().tolist(), order)


def render_preview(
    records: Sequence[LineRecord],
    config: Config,
    variants: int = 4,
    seed: int = 0,
    device: torch.device | str = "cpu",
    font_path: str | Path | None = None,
) -> np.ndarray:
    """The collage as a BGR uint8 image: per record, one plain row (marked by a green bar) and
    ``variants`` augmented rows, each followed by the transcription."""
    height = config.preprocessing.line_height
    font = load_font(max(10, round(height * 0.5)), font_path)
    groups = [
        (augmented_rows(record, config, variants, seed + number, device), record.text)
        for number, record in enumerate(records)
    ]
    image_width = max(row.shape[1] for rows, _ in groups for row in rows) + 8
    text_width = max(int(font.getlength(text)) for _, text in groups) + 24
    tiles: list[np.ndarray] = []
    for rows, text in groups:
        label = Image.new("RGB", (text_width, height), (255, 255, 255))
        ImageDraw.Draw(label).text((12, height // 2), text, font=font, fill=_TEXT_COLOUR, anchor="lm")
        label_bgr = np.asarray(label)[:, :, ::-1]
        for number, row in enumerate(rows):
            tile = np.full((height, image_width + text_width, 3), 255, dtype=np.uint8)
            tile[:, : row.shape[1]] = row
            if number == 0:
                tile[:, image_width - 4 : image_width] = _PLAIN_MARK
            tile[:, image_width:] = label_bgr
            tiles += [tile, np.full((2, tile.shape[1], 3), 230, dtype=np.uint8)]
        tiles.append(np.full((8, image_width + text_width, 3), 120, dtype=np.uint8))
    return np.concatenate(tiles)
