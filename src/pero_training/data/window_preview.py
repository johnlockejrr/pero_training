"""Visual check of window samples (``pero-training data window-preview``): per window, the model input
(right padding hatched) and below it, for every piece, its label text squeezed to the piece's extent, so
that each character stands roughly under its image. A green edge marks the start or end of a source line, a
red one a cut inside a line."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from pero_training.augment.preview import load_font
from pero_training.data.windows import Window, WindowSettings

_WHOLE, _CUT = (60, 160, 40), (40, 40, 220)  # BGR


def render_window(
    window: Window, settings: WindowSettings, font_path: str | Path | None = None, scale: float = 1.0
) -> np.ndarray:
    """The preview rows of one window as a BGR uint8 image, ``settings.width * scale`` wide."""
    height = settings.line_height
    padded = np.full((height, settings.width, 3), 225, dtype=np.uint8)
    rows, columns = np.indices(padded.shape[:2])
    padded[(rows + columns) % 12 < 2] = 170
    padded[:, : window.image.shape[1]] = window.image
    label = np.full((height, settings.width, 3), 255, dtype=np.uint8)
    font = load_font(round(height * 0.6), font_path)
    lines = window.text.split(settings.separator)
    for piece, text in zip(window.placement.slices, lines, strict=True):
        x0, x1 = round(piece.input_start), round(piece.input_end)
        natural = max(1, int(np.ceil(font.getlength(text))))
        strip = Image.new("RGB", (natural, height), (255, 255, 255))
        ImageDraw.Draw(strip).text((0, height / 2), text, font=font, fill=(0, 0, 0), anchor="lm")
        label[:, x0:x1] = cv2.resize(np.asarray(strip), (x1 - x0, height), interpolation=cv2.INTER_AREA)
        for edge, whole in ((x0, piece.starts_line), (x1 - 3, piece.ends_line)):
            label[:, max(edge, 0) : max(edge, 0) + 3] = _WHOLE if whole else _CUT
    image = np.concatenate([padded, label, np.full((6, settings.width, 3), 120, dtype=np.uint8)])
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def render_windows(
    windows: Sequence[Window],
    settings: WindowSettings,
    font_path: str | Path | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    return np.concatenate([render_window(window, settings, font_path, scale) for window in windows])
