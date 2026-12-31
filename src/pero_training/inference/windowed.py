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
  overlap shows it whole in the neighbouring chunk. Consecutive chunk texts are joined where they agree, at
  the overlap length closest to the expected one (:func:`merge_overlap`), so the text of the overlap
  appears once.

Every line gets the confidence of its window (the lowest of its chunks). :class:`WindowedReader` records
which window and columns showed each line (``pieces``), and counts mismatches and re-read lines.
"""

from __future__ import annotations

import dataclasses
import time
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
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
    batch_size: int = 64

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
    """Join the texts of two consecutive chunks whose images overlap by about ``expected`` characters.

    Every overlap length ``k`` from ``expected / 2`` to ``2 * expected + 4`` is scored by how well the end of
    ``left`` agrees with the start of ``right`` (``difflib`` ratio), less a penalty for the distance from
    ``expected``. In repetitive text (dot leaders, columns of numbers) many lengths agree equally well, and
    the penalty picks the one closest to ``expected`` instead of the longest repetition. The texts are joined
    at a matching character near the middle of the chosen overlap. Without an overlap of agreement at
    least 0.5, ``expected`` characters of ``right`` are dropped; with ``expected`` 0 the texts are
    concatenated."""
    if expected <= 0:
        return left + right
    best: tuple[float, int, SequenceMatcher[str]] | None = None
    for length in range(max(1, expected // 2), min(len(left), len(right), 2 * expected + 4) + 1):
        matcher = SequenceMatcher(None, left[-length:], right[:length], autojunk=False)
        score = matcher.ratio() - 0.25 * abs(length - expected) / expected
        if matcher.ratio() >= 0.5 and (best is None or score > best[0]):
            best = (score, length, matcher)
    if best is None:
        return left + right[expected:]
    _, length, matcher = best
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    block = min(blocks, key=lambda b: abs(b.a + b.size / 2 - length / 2))
    middle = block.size // 2
    return left[: len(left) - length + block.a + middle] + right[block.b + middle :]


def resized_line(record: LineRecord, line_height: int) -> np.ndarray:
    """The plain crop resized to ``line_height`` like `pero_training.data.batching.LineCollator` does."""
    width = int(input_widths(np.array([record.plain_width]), np.array([record.plain_height]), line_height)[0])
    image = record.plain_image()
    if image.shape[:2] != (line_height, width):
        shrink = width < record.plain_width
        interpolation = cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
        image = cv2.resize(image, (width, line_height), interpolation=interpolation)
    return image


@dataclasses.dataclass(frozen=True, slots=True)
class PreparedPage:
    """The lines of one page resized to the line height (``images``), with their IDs and source widths,
    and the windows over them (``plans`` and the rendered ``windows``): the CPU work, done by
    :func:`prepare_page` (in loader workers by :func:`evaluate_windowed`)."""

    line_ids: tuple[str, ...]
    widths: tuple[int, ...]  # of the source crops
    images: tuple[np.ndarray, ...]
    plans: tuple[WindowPlan, ...]
    windows: tuple[Window, ...]


def render(
    plan: WindowPlan, line_ids: Sequence[str], widths: Sequence[int], images: Sequence[np.ndarray]
) -> Window:
    """The window image of ``plan`` over a page's resized line ``images`` (source crops ``widths`` wide),
    and its placement (no label)."""
    height = images[0].shape[0]
    canvas = np.zeros((height, plan.width, 3), dtype=np.uint8)
    slices = []
    for piece in plan.pieces:
        image, width = images[piece.line], widths[piece.line]
        canvas[:, piece.x : piece.x + piece.end - piece.start] = image[:, piece.start : piece.end]
        scale = image.shape[1] / width
        slices.append(
            SourceSlice(
                line_ids[piece.line],
                piece.start / scale,
                min(piece.end / scale, float(width)),
                0,
                0,
                float(piece.x),
                scale,
                width,
                0,  # the text is not known at inference
            )
        )
    return Window(canvas, "", SamplePlacement(tuple(slices), plan.width))


def prepare_page(records: Sequence[LineRecord], settings: WindowedSettings) -> PreparedPage:
    """Resize the lines of one page (``records`` in reading order) and render its windows."""
    images = tuple(resized_line(record, settings.line_height) for record in records)
    line_ids = tuple(record.line_id for record in records)
    widths = tuple(record.plain_width for record in records)
    plans = tuple(plan_windows([image.shape[1] for image in images], settings))
    windows = tuple(render(plan, line_ids, widths, images) for plan in plans)
    return PreparedPage(line_ids, widths, images, plans, windows)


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
        return next(self.read_pages([prepare_page(records, self.settings)]))[1]

    def read_pages(self, pages: Iterable[PreparedPage]) -> Iterator[tuple[PreparedPage, list[Prediction]]]:
        """Each of ``pages`` with the predictions of its lines, in order. The windows of consecutive pages
        share batches of ``batch_size``; a page is yielded once all its windows are read."""
        size = self.settings.batch_size
        waiting: list[tuple[list[Prediction], Window]] = []
        pending: deque[tuple[PreparedPage, list[Prediction]]] = deque()

        def run(count: int) -> None:
            batch = waiting[:count]
            del waiting[:count]
            for (out, _), prediction in zip(batch, self._recognize([w for _, w in batch]), strict=True):
                out.append(prediction)

        for page in pages:
            out: list[Prediction] = []
            pending.append((page, out))
            waiting.extend((out, window) for window in page.windows)
            while len(waiting) >= size:
                run(size)
            while pending and len(pending[0][1]) == len(pending[0][0].windows):
                page_done, done = pending.popleft()
                yield page_done, self._finish(page_done, done)
        while waiting:
            run(size)
        for page_done, done in pending:
            yield page_done, self._finish(page_done, done)

    def _finish(self, page: PreparedPage, predictions: list[Prediction]) -> list[Prediction]:
        settings = self.settings
        count = len(page.line_ids)
        first_window = self.stats.windows
        self.stats.windows += len(page.plans)
        texts: list[str | None] = [None] * count
        confidences: list[float | None] = [None] * count
        chunks: dict[int, list[tuple[Piece, Prediction]]] = {}
        reread: list[int] = []
        for number, (plan, prediction) in enumerate(zip(page.plans, predictions, strict=True)):
            for piece in plan.pieces:
                shown = {
                    "window": first_window + number,
                    "x": piece.x,
                    "start": piece.start,
                    "end": piece.end,
                }
                self.pieces.setdefault(page.line_ids[piece.line], []).append(shown)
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
        if reread:  # rare: read at once, in batches of their own
            self.stats.reread_lines += len(reread)
            alone = [
                render(
                    WindowPlan((Piece(line, 0, page.images[line].shape[1], 0),)),
                    page.line_ids,
                    page.widths,
                    page.images,
                )
                for line in reread
            ]
            for number, line in enumerate(reread):
                shown = {
                    "window": self.stats.windows + number,
                    "x": 0,
                    "start": 0,
                    "end": page.images[line].shape[1],
                }
                self.pieces[page.line_ids[line]].append(shown)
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


class _Pages:
    """The prepared pages of ``groups`` (sample lists) of ``dataset``: a map-style dataset for loader
    workers."""

    def __init__(self, dataset: Any, groups: list[list[int]], settings: WindowedSettings) -> None:
        self.dataset, self.groups, self.settings = dataset, groups, settings

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, number: int) -> PreparedPage:
        return prepare_page([self.dataset[sample] for sample in self.groups[number]], self.settings)


def _same(page: PreparedPage) -> PreparedPage:
    return page


def evaluate_windowed(
    dataset: Any, reader: WindowedReader, samples: np.ndarray, settings: Any = None, workers: int = 0
) -> Any:
    """Read ``samples`` of ``dataset`` page by page with ``reader`` and score them like
    `pero_training.evaluation.evaluate_predictions`; the evaluation's timing and info get the window
    statistics. ``workers`` loader processes read and prepare the pages."""
    from pero_training.evaluation.evaluator import evaluate_predictions

    predictions: dict[str, Prediction] = {}
    begin = time.perf_counter()
    groups = page_groups(dataset, samples)
    loader: torch.utils.data.DataLoader[PreparedPage] = torch.utils.data.DataLoader(
        _Pages(dataset, groups, reader.settings),  # type: ignore[arg-type]
        batch_size=None,
        collate_fn=_same,  # type: ignore[arg-type]
        num_workers=workers,
        prefetch_factor=4 if workers else None,
    )
    for page, page_predictions in reader.read_pages(loader):
        predictions.update(zip(page.line_ids, page_predictions, strict=True))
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
