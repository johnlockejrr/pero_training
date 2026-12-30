"""Windowed inference: a window-trained model reads several lines of a page at once.

The lines of a page, in reading order and resized to the model's line height, are packed side by side into
fixed-width windows (:func:`plan_windows`), as in training (`pero_training.data.windows`) but without
labels, so no alignment is needed:

* **Packing.** Whole lines are added to a window, separated by ``gap`` columns, while they fit into
  ``width`` columns (and at most ``max_lines`` lines). The prediction of a window is split at the line
  separator, and the parts go to its lines in order.
* **Mismatch.** If a window's prediction has another number of lines than the window shows, its line
  membership is unknown. ``on_mismatch="reread"`` (default) reads each of its lines again alone;
  ``"keep"`` assigns the parts in order (missing lines get empty text, surplus parts join the last line).
* **Long lines.** A line wider than ``width`` is read in chunks of ``width`` columns that overlap by at
  least ``overlap`` columns (the last chunk ends at the line's end). A chunk edge may cut a character; the
  overlap shows it whole in the neighbouring chunk. Consecutive chunk texts are joined in the middle of
  their longest common piece of text near the seam (:func:`merge_overlap`), so the text of the overlap
  appears once.

Every line gets the confidence of its window (the lowest of its chunks). :class:`WindowedReader` records
which window and columns showed each line (``pieces``), and counts mismatches and re-read lines.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any, Literal

import cv2
import numpy as np
import torch

from pero_training.augment import model_input
from pero_training.contracts import LineRecord, SamplePlacement, SourceSlice
from pero_training.data.batching import input_widths
from pero_training.data.windows import Window, WindowCollator, WindowSettings
from pero_training.evaluation.evaluator import Prediction, Recognizer


@dataclasses.dataclass(frozen=True, slots=True)
class WindowedSettings:
    """Window geometry in columns of the model input. ``overlap``: least overlap of the chunks of a long
    line; ``max_lines``: most lines per window (None: as many as fit); ``batch_size``: windows per
    recognizer call."""

    width: int = 3072
    gap: int = 32
    line_height: int = 48
    overlap: int = 384
    max_lines: int | None = None
    separator: str = "\n"
    on_mismatch: Literal["reread", "keep"] = "reread"
    batch_size: int = 16

    def __post_init__(self) -> None:
        if self.width < 1 or self.line_height < 1 or self.batch_size < 1:
            raise ValueError("width, line_height and batch_size must be positive")
        if self.gap < 0 or not 0 <= self.overlap < self.width:
            raise ValueError("gap must not be negative, and overlap must lie in [0, width)")
        if self.max_lines is not None and self.max_lines < 1:
            raise ValueError("max_lines must be positive")
        if self.on_mismatch not in ("reread", "keep"):
            raise ValueError(f"unknown on_mismatch {self.on_mismatch!r}")

    def describe(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True)
class Piece:
    """Columns ``[start, end)`` of resized line ``line`` (an index into the page's lines), shown from
    window column ``x`` on."""

    line: int
    start: int
    end: int
    x: int


@dataclasses.dataclass(frozen=True, slots=True)
class WindowPlan:
    """The pieces of one window. ``chunk``: the window shows one chunk of a long line."""

    pieces: tuple[Piece, ...]
    chunk: bool = False

    @property
    def width(self) -> int:
        last = self.pieces[-1]
        return last.x + last.end - last.start


def chunk_starts(width: int, window: int, overlap: int) -> list[int]:
    """Starts of the chunks of a line ``width`` columns wide: steps of ``window - overlap``; the last
    chunk ends at the line's end (its overlap with the previous one may be larger)."""
    if width <= window:
        return [0]
    starts = list(range(0, width - window, window - overlap))
    return [*starts, width - window]


def plan_windows(widths: Sequence[int], settings: WindowedSettings) -> list[WindowPlan]:
    """Windows for the lines of one page (resized ``widths``, in reading order)."""
    plans: list[WindowPlan] = []
    current: list[Piece] = []
    end = 0

    def flush() -> None:
        nonlocal current, end
        if current:
            plans.append(WindowPlan(tuple(current)))
        current, end = [], 0

    for line, width in enumerate(int(w) for w in widths):
        if width > settings.width:
            flush()
            for start in chunk_starts(width, settings.width, settings.overlap):
                plans.append(WindowPlan((Piece(line, start, start + settings.width, 0),), chunk=True))
            continue
        x = end + settings.gap if current else 0
        full = settings.max_lines is not None and len(current) >= settings.max_lines
        if current and (x + width > settings.width or full):
            flush()
            x = 0
        current.append(Piece(line, 0, width, x))
        end = x + width
    flush()
    return plans


def merge_overlap(left: str, right: str, expected: int) -> str:
    """Join the texts of two consecutive chunks that share about ``expected`` characters: in the middle
    of their longest common block within ``2 * expected + 4`` characters of the seam. Without a common
    block of at least 3 characters, ``expected`` characters of ``right`` are dropped instead."""
    reach = 2 * expected + 4
    tail, head = left[-reach:], right[:reach]
    match = SequenceMatcher(None, tail, head, autojunk=False).find_longest_match(0, len(tail), 0, len(head))
    if match.size >= min(3, max(expected, 1)):
        middle = match.size // 2
        return left[: len(left) - len(tail) + match.a + middle] + right[match.b + middle :]
    return left + right[expected:]


def resized_line(record: LineRecord, line_height: int) -> np.ndarray:
    """The plain crop resized to ``line_height`` like `pero_training.data.batching.LineCollator` does."""
    width = int(input_widths(np.array([record.plain_width]), np.array([record.plain_height]), line_height)[0])
    image = record.plain_image()
    if image.shape[:2] != (line_height, width):
        shrink = width < record.plain_width
        interpolation = cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
        image = cv2.resize(image, (width, line_height), interpolation=interpolation)
    return image


def render(plan: WindowPlan, records: Sequence[LineRecord], images: Sequence[np.ndarray]) -> Window:
    """The window image of ``plan`` over the page's ``records`` (with their resized ``images``), and its
    placement (no label)."""
    height = images[0].shape[0]
    canvas = np.zeros((height, plan.width, 3), dtype=np.uint8)
    slices = []
    for piece in plan.pieces:
        record, image = records[piece.line], images[piece.line]
        canvas[:, piece.x : piece.x + piece.end - piece.start] = image[:, piece.start : piece.end]
        scale = image.shape[1] / record.plain_width
        slices.append(
            SourceSlice(
                record.line_id,
                piece.start / scale,
                min(piece.end / scale, float(record.plain_width)),
                0,
                0,
                float(piece.x),
                scale,
                record.plain_width,
                len(record.text),
            )
        )
    return Window(canvas, "", SamplePlacement(tuple(slices), plan.width))


@dataclasses.dataclass(slots=True)
class WindowedStats:
    windows: int = 0
    packed_windows: int = 0
    chunk_windows: int = 0
    long_lines: int = 0
    mismatched_windows: int = 0
    reread_lines: int = 0
    recognition_seconds: float = 0.0


class WindowedReader:
    """Reads the lines of pages with ``recognizer`` (any recognizer of `LineBatch` batches, e.g.
    `pero_training.models.build_recognizer` of a window-trained model) through windows."""

    def __init__(
        self,
        recognizer: Recognizer,
        settings: WindowedSettings,
        device: torch.device | str = "cpu",
        channel_order: Literal["bgr", "rgb"] = "bgr",
    ) -> None:
        self.recognizer, self.settings, self.device = recognizer, settings, torch.device(device)
        geometry = WindowSettings(width=settings.width, gap=settings.gap, line_height=settings.line_height)
        self.collator = WindowCollator(geometry, channel_order)
        self.stats = WindowedStats()
        #: line ID -> the windows (number, x, columns of the resized line) that showed it.
        self.pieces: dict[str, list[dict[str, int]]] = {}

    def _recognize(self, windows: Sequence[Window]) -> list[Prediction]:
        predictions: list[Prediction] = []
        cuda = self.device.type == "cuda"
        for first in range(0, len(windows), self.settings.batch_size):
            batch = model_input(self.collator(windows[first : first + self.settings.batch_size]), self.device)
            if cuda:
                torch.cuda.synchronize(self.device)
            begin = time.perf_counter()
            with torch.inference_mode():
                predictions.extend(self.recognizer(batch))
            if cuda:
                torch.cuda.synchronize(self.device)
            self.stats.recognition_seconds += time.perf_counter() - begin
        return predictions

    def read_page(self, records: Sequence[LineRecord]) -> list[Prediction]:
        """Predictions for the lines of one page, ``records`` in reading order."""
        settings = self.settings
        images = [resized_line(record, settings.line_height) for record in records]
        plans = plan_windows([image.shape[1] for image in images], settings)
        windows = [render(plan, records, images) for plan in plans]
        predictions = self._recognize(windows)
        first_window = self.stats.windows
        self.stats.windows += len(plans)
        texts: list[str | None] = [None] * len(records)
        confidences: list[float | None] = [None] * len(records)
        chunks: dict[int, list[tuple[Piece, Prediction]]] = {}
        reread: list[int] = []
        for number, (plan, prediction) in enumerate(zip(plans, predictions, strict=True)):
            for piece in plan.pieces:
                shown = {
                    "window": first_window + number,
                    "x": piece.x,
                    "start": piece.start,
                    "end": piece.end,
                }
                self.pieces.setdefault(records[piece.line].line_id, []).append(shown)
            if plan.chunk:
                self.stats.chunk_windows += 1
                chunks.setdefault(plan.pieces[0].line, []).append((plan.pieces[0], prediction))
                continue
            self.stats.packed_windows += 1
            parts = prediction.text.split(settings.separator)
            lines = [piece.line for piece in plan.pieces]
            if len(parts) != len(lines):
                self.stats.mismatched_windows += 1
                if settings.on_mismatch == "reread" and len(lines) > 1:
                    reread.extend(lines)
                    continue
                if len(parts) < len(lines):
                    parts += [""] * (len(lines) - len(parts))
                else:  # surplus parts join the last line
                    parts = [*parts[: len(lines) - 1], " ".join(parts[len(lines) - 1 :])]
            for line, part in zip(lines, parts, strict=True):
                texts[line], confidences[line] = part, prediction.confidence
        for line, parts_of_line in chunks.items():
            self.stats.long_lines += 1
            texts[line], confidences[line] = self._merge_chunks(parts_of_line)
        if reread:
            self.stats.reread_lines += len(reread)
            alone = [
                render(WindowPlan((Piece(line, 0, images[line].shape[1], 0),)), records, images)
                for line in reread
            ]
            self.stats.windows += len(alone)
            for line, prediction in zip(reread, self._recognize(alone), strict=True):
                texts[line] = prediction.text.replace(settings.separator, " ")
                confidences[line] = prediction.confidence
        return [
            Prediction(text or "", confidence) for text, confidence in zip(texts, confidences, strict=True)
        ]

    def _merge_chunks(self, shown: list[tuple[Piece, Prediction]]) -> tuple[str, float | None]:
        separator = self.settings.separator
        (piece, prediction), *rest = shown
        text = prediction.text.replace(separator, " ")
        confidences = [prediction.confidence]
        for (previous, _), (piece, prediction) in zip(shown, rest, strict=False):
            chunk = prediction.text.replace(separator, " ")
            overlap = previous.end - piece.start
            per_column = len(text) / max(previous.end, 1) if text else len(chunk) / (piece.end - piece.start)
            text = merge_overlap(text, chunk, round(overlap * per_column))
            confidences.append(prediction.confidence)
        known = [c for c in confidences if c is not None]
        return text, (min(known) if known else None)


def page_groups(dataset: Any, samples: np.ndarray) -> list[list[int]]:
    """``samples`` grouped by page (and split and member dataset), each group in reading order (lines
    without one keep their sample order, after the ordered ones). Lines without a page are groups of one."""
    index = dataset.index
    samples = np.unique(np.asarray(samples, dtype=np.int64))
    page, split = index["page"][samples], index["split"][samples]
    order = index["reading_order"][samples].astype(np.int64)
    member = index["dataset"][samples] if hasattr(dataset, "datasets") else np.zeros_like(split)
    groups: dict[tuple[int, int, int] | int, list[tuple[int, int]]] = {}
    for sample, p, sp, m, o in zip(
        samples.tolist(), page.tolist(), split.tolist(), member.tolist(), order.tolist(), strict=True
    ):
        key: tuple[int, int, int] | int = (int(m), int(sp), int(p)) if p != 0 else -1 - sample
        groups.setdefault(key, []).append((o if o >= 0 else 1 << 62, sample))
    return [[sample for _, sample in sorted(group)] for group in groups.values()]


def evaluate_windowed(dataset: Any, reader: WindowedReader, samples: np.ndarray, settings: Any = None) -> Any:
    """Read ``samples`` of ``dataset`` page by page with ``reader`` and score them like
    `pero_training.evaluation.evaluate_predictions`; the evaluation's timing and info get the window
    statistics."""
    from pero_training.evaluation.evaluator import evaluate_predictions

    predictions: dict[str, Prediction] = {}
    begin = time.perf_counter()
    groups = page_groups(dataset, samples)
    for group in groups:
        records = [dataset[sample] for sample in group]
        for record, prediction in zip(records, reader.read_page(records), strict=True):
            predictions[record.line_id] = prediction
    total = time.perf_counter() - begin
    evaluation = evaluate_predictions(dataset, predictions, samples, settings)
    stats = dataclasses.asdict(reader.stats)
    recognition = stats["recognition_seconds"]
    timing = {
        "device": str(reader.device),
        "device_name": torch.cuda.get_device_name(reader.device) if reader.device.type == "cuda" else "cpu",
        "pages": len(groups),
        "lines": len(predictions),
        "recognition_seconds": round(recognition, 4),
        "total_seconds": round(total, 4),
        "lines_per_second": round(len(predictions) / recognition, 2) if recognition else None,
    }
    return dataclasses.replace(evaluation, timing=timing, info={**evaluation.info, "windowed": stats})
