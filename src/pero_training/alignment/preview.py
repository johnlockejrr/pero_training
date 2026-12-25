"""Visual check of alignments (``pero-training data align-preview``): per line, its crop with the span
boundaries drawn over it, and below it a strip with each span's text centred in the span's extent.
Spans alternate between two colours; low-confidence spans are drawn paler; failed lines are marked with
a red bar and their failure reason."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from pero_training.augment.preview import load_font
from pero_training.contracts import LineRecord

_COLOURS = ((40, 110, 230), (230, 120, 30))  # RGB, alternating spans
_FAILED = (0, 0, 200)  # BGR


def _blend(colour: tuple[int, int, int], weight: float) -> tuple[int, int, int]:
    return tuple(round(255 - (255 - c) * weight) for c in colour)  # type: ignore[return-value]


def render_line(
    record: LineRecord,
    report: dict[str, Any] | None,
    height: int = 48,
    font_path: str | Path | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """The preview rows of one line as a BGR uint8 image (``scale`` enlarges the crop horizontally and
    vertically after resizing it to ``height``)."""
    image = record.plain_image()
    factor = height / image.shape[0] * scale
    width = max(1, round(image.shape[1] * factor))
    rows = max(1, round(height * scale))
    crop = cv2.resize(image, (width, rows), interpolation=cv2.INTER_AREA)
    strip = Image.new("RGB", (width, rows), (255, 255, 255))
    draw = ImageDraw.Draw(strip)
    font = load_font(max(10, round(rows * 0.45)), font_path)
    alignment = record.alignment
    overlay = crop.copy()
    if alignment is not None:
        for number, span in enumerate(alignment.spans):
            x0, x1 = span.x_start * factor, span.x_end * factor
            confidence = 1.0 if span.confidence is None else span.confidence
            colour = _blend(_COLOURS[number % 2], 0.35 + 0.65 * confidence)
            draw.rectangle([x0, 0, max(x0, x1 - 1), rows - 1], fill=_blend(colour, 0.25), outline=colour)
            text = record.text[span.text_start : span.text_end]
            draw.text(((x0 + x1) / 2, rows / 2), text, font=font, fill=(0, 0, 0), anchor="mm")
            bgr = colour[::-1]
            cv2.line(overlay, (round(x0), 0), (round(x0), rows - 1), bgr, 1)
        crop = cv2.addWeighted(overlay, 0.6, crop, 0.4, 0)
    if alignment is None or not alignment.spans:
        report = report or {}
        reason = report.get("reason") or "not aligned"
        recognized = report.get("recognized")
        lines = [f"{reason}: {record.text}"]
        if recognized is not None:
            lines.append(f"model: {recognized}")
        small = load_font(max(10, round(rows * 0.3)), font_path)
        width = max(width, *(int(small.getlength(text)) + 12 for text in lines))
        crop = np.pad(crop, ((0, 0), (0, width - crop.shape[1]), (0, 0)), constant_values=255)
        crop[:, :4] = _FAILED
        strip = Image.new("RGB", (width, rows), (255, 255, 255))
        draw = ImageDraw.Draw(strip)
        for number, text in enumerate(lines):
            y = rows * (number + 1) / (len(lines) + 1)
            draw.text((6, y), text, font=small, fill=_FAILED[::-1], anchor="lm")
    label = np.asarray(strip)[:, :, ::-1]
    return np.concatenate([crop, label, np.full((3, width, 3), 200, dtype=np.uint8)])


def render_preview(
    lines: Sequence[tuple[LineRecord, dict[str, Any] | None]],
    height: int = 48,
    font_path: str | Path | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """A collage of :func:`render_line` rows, left-aligned on a white background."""
    tiles = [render_line(record, report, height, font_path, scale) for record, report in lines]
    width = max(tile.shape[1] for tile in tiles)
    padded = [np.pad(t, ((0, 0), (0, width - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
    return np.concatenate(padded)
