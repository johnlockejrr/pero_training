"""Training samples that show several consecutive lines of a page: fixed-width windows over the lines
laid side by side.

The lines of a page, in reading order and resized to the model's line height, form one long horizontal
sequence with a gap between neighbours. A **window** is a piece of this sequence at most
:attr:`WindowSettings.width` columns wide. It may start and end inside a line. Its label is the text of
the pieces it shows, one line each, joined by :attr:`WindowSettings.separator`.

The label must be exactly what the image shows, so its text comes only from the lines' alignments
(`pero_training.data.alignments`, docs/alignment.md):

* **Cuts.** A line is cut only at the centre of a space between two words (:func:`safe_cuts`), at least
  ``edge_margin`` line heights away from the span of the character on either side. CTC spans are
  approximate; the margin keeps their error from leaving a piece of a character in the image or cutting
  one off. No character is ever shown partly, and its label is never guessed from text lengths. Where
  the nominal window edge falls between two cuts, the piece ends at the last cut before it (or starts at
  the first cut after it) and the rest of the window is right padding.
* **Rejection.** For every piece, also for whole lines, the alignment must account for all visible text
  (:meth:`~pero_training.contracts.Alignment.text_within`). If it does not (no alignment, a failed one,
  or uncovered text that may be visible) the whole window is rejected (:class:`WindowRejected`), and
  :class:`PageWindows` draws another one. Characters the alignment places outside the crop are not shown
  and not in the label.

:class:`PageWindows` draws windows from a dataset, choosing the lines by the index alone, so that only the
records of one window are read at a time. Lines may be augmented before the window is cut: geometric
augmentation maps the spans together with the image.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Sequence
from typing import Literal

import cv2
import numpy as np
import torch

from pero_training.contracts import AlignmentStatus, LineBatch, LineRecord, SamplePlacement, SourceSlice
from pero_training.data.batching import batch_seed, input_widths
from pero_training.data.lmdb import LineDataset
from pero_training.data.mixture import DatasetMixture


@dataclasses.dataclass(frozen=True, slots=True)
class WindowSettings:
    """Geometry and acceptance of windows; lengths in columns of the model input unless noted.

    * ``width``: the window (at most; the rest is right padding);
    * ``gap``: columns between lines, filled with ``gap_value`` (0, black: a visible separator);
    * ``min_lines``: windows showing fewer lines are rejected;
    * ``edge_margin``: least distance of a cut from the neighbouring characters' spans, as a fraction of
      the line height;
    * ``min_confidence``: least confidence of the characters on both sides of a cut (spans without a
      confidence, e.g. from PAGE geometry, pass);
    * ``separator``: joins the lines of the label.
    """

    width: int = 3072
    gap: int = 32
    line_height: int = 48
    min_lines: int = 2
    edge_margin: float = 0.1
    min_confidence: float = 0.5
    separator: str = "\n"
    gap_value: int = 0

    def __post_init__(self) -> None:
        if self.width < 1 or self.line_height < 1 or self.min_lines < 1:
            raise ValueError("width, line_height and min_lines must be positive")
        if self.gap < 0 or self.edge_margin < 0:
            raise ValueError("gap and edge_margin must not be negative")
        if not 0 <= self.min_confidence <= 1 or not 0 <= self.gap_value <= 255:
            raise ValueError("min_confidence must lie in [0, 1] and gap_value in [0, 255]")


class WindowRejected(ValueError):
    """The window cannot be labelled reliably. ``reason``: ``no_alignment`` (a shown line has none, or a
    failed one), ``uncovered_text`` (a shown line has text of unknown position that may be visible) or
    ``too_few_lines``."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclasses.dataclass(frozen=True, slots=True)
class Window:
    """``image`` ``[line_height, context width, 3]`` (uint8 BGR, without right padding), the label
    ``text`` and the ``placement`` of the shown pieces; ``placement.slices[i]`` shows line ``i`` of the
    label and says whether it starts or ends its source line."""

    image: np.ndarray
    text: str
    placement: SamplePlacement

    @property
    def sample_id(self) -> str:
        """The first line, the crop column the window starts at, and the number of lines."""
        first = self.placement.slices[0]
        return f"{first.line_id}@{round(first.crop_start)}+{len(self.placement.slices)}"


def safe_cuts(record: LineRecord, settings: WindowSettings) -> np.ndarray:
    """Crop columns (sorted) where ``record`` may be cut: the centre of every space between two words
    whose neighbouring characters are both aligned, confident and ``edge_margin`` away from the cut."""
    alignment = record.alignment
    if alignment is None:
        return np.zeros(0, dtype=np.int64)
    margin = settings.edge_margin * record.plain_height
    spans = [s for s in alignment.spans if record.text[s.text_start : s.text_end].strip()]
    cuts = []
    for left, right in itertools.pairwise(spans):
        between = record.text[left.text_end : right.text_start]
        if not between or between.strip():
            continue  # no space, or uncovered text of unknown position
        cut = round((left.x_end + right.x_start) / 2)
        confident = all(
            s.confidence is None or s.confidence >= settings.min_confidence for s in (left, right)
        )
        if confident and left.x_end + margin <= cut <= right.x_start - margin:
            cuts.append(cut)
    return np.array(cuts, dtype=np.int64)


def _shown_text(record: LineRecord, start: int, end: int) -> tuple[int, int]:
    """The raw-text range shown by crop columns ``[start, end)``, without the spaces at cuts."""
    alignment, text = record.alignment, record.text
    if alignment is None or alignment.status is AlignmentStatus.FAILED:
        raise WindowRejected("no_alignment", f"line {record.line_id} has no usable alignment")
    shown = alignment.text_within(start, end, text)
    if shown is None:
        raise WindowRejected(
            "uncovered_text", f"line {record.line_id}: columns [{start}, {end}) may show unaligned text"
        )
    first, last = shown
    # Spaces at the ends of the line belong to it even if no span covers them; spaces at a cut do not.
    if start == 0 and not text[:first].strip():
        first = 0
    if end == record.plain_width and not text[last:].strip():
        last = len(text)
    if start > 0:
        first += len(text[first:last]) - len(text[first:last].lstrip())
    if end < record.plain_width:
        last = first + len(text[first:last].rstrip())
    return first, last


def build_window(records: Sequence[LineRecord], start: float, settings: WindowSettings) -> Window:
    """The window over consecutive lines ``records`` that starts at the fraction ``start`` (0 to 1) of the
    first one. Lines beyond the window's end are not used. Raises :class:`WindowRejected`."""
    if not 0 <= start < 1:
        raise ValueError(f"start {start} outside [0, 1)")
    height = settings.line_height
    pieces: list[np.ndarray] = []
    slices: list[SourceSlice] = []
    texts: list[str] = []
    position = 0
    for number, record in enumerate(records):
        width = record.plain_width
        resized = int(input_widths(np.array([width]), np.array([record.plain_height]), height)[0])
        scale = resized / width
        first = 0
        cuts = safe_cuts(record, settings)
        if number == 0 and start > 0:
            after = cuts[cuts >= start * width]
            if len(after) == 0:
                continue  # nothing after the last cut can be shown alone: start at the next line
            first = int(after[0])
        begin = position + (settings.gap if slices else 0)
        room = settings.width - begin
        last = width
        if _columns(width - first, scale) > room:
            before = [int(c) for c in cuts if c > first and _columns(int(c) - first, scale) <= room]
            if not before:
                break
            last = before[-1]
        text_start, text_end = _shown_text(record, first, last)
        if text_start >= text_end:
            raise WindowRejected("uncovered_text", f"line {record.line_id}: a piece without text")
        columns = _columns(last - first, scale)
        if slices:
            pieces.append(np.full((height, settings.gap, 3), settings.gap_value, dtype=np.uint8))
        crop = record.plain_image()[:, first:last]
        if crop.shape[:2] != (height, columns):
            shrink = columns < last - first
            crop = cv2.resize(
                crop, (columns, height), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
            )
        pieces.append(crop)
        slices.append(
            SourceSlice(
                record.line_id,
                float(first),
                float(last),
                text_start,
                text_end,
                float(begin),
                columns / (last - first),  # the piece fills its columns exactly
                width,
                len(record.text),
            )
        )
        texts.append(record.text[text_start:text_end])
        position = begin + columns
        if last < width:
            break
    if len(slices) < settings.min_lines:
        raise WindowRejected(
            "too_few_lines", f"the window shows {len(slices)} line(s), fewer than {settings.min_lines}"
        )
    placement = SamplePlacement(tuple(slices), position)
    return Window(np.concatenate(pieces, axis=1), settings.separator.join(texts), placement)


def _columns(crop_columns: int, scale: float) -> int:
    return max(1, round(crop_columns * scale))


@dataclasses.dataclass(frozen=True, slots=True)
class WindowDraw:
    """A window and the reasons for which the draws before it were rejected."""

    window: Window
    rejected: tuple[str, ...]


class PageWindows:
    """Random windows over the pages of ``dataset`` (opened with its alignment set), restricted to
    ``samples`` (e.g. a split; default: all lines). ``windows[n]`` is a pure function of ``seed`` and
    ``n``, so it works as an endless map-style dataset with any number of loader workers.

    The lines of a window are consecutive in the page's reading order; a line that is not selected or not
    in the dataset (e.g. without a transcription) separates the lines around it. A start is drawn
    uniformly from the columns of all sequences of at least ``min_lines`` lines. ``augment`` (e.g.
    `pero_training.augment.RecordAugmenter`) is applied to every line before the window is cut."""

    def __init__(
        self,
        dataset: LineDataset | DatasetMixture,
        settings: WindowSettings,
        samples: np.ndarray | None = None,
        seed: int = 0,
        augment: Callable[[LineRecord, np.random.Generator], LineRecord] | None = None,
        max_attempts: int = 100,
    ) -> None:
        self.dataset, self.settings, self.seed = dataset, settings, seed
        self.augment, self.max_attempts = augment, max_attempts
        index = dataset.index
        chosen = np.arange(len(index)) if samples is None else np.unique(np.asarray(samples, dtype=np.int64))
        page, order = index["page"][chosen], index["reading_order"][chosen].astype(np.int64)
        split = index["split"][chosen]
        # A mixture of datasets (`pero_training.data.mixture`) has page hashes per dataset.
        dataset_column = index["dataset"][chosen] if hasattr(dataset, "datasets") else np.zeros_like(split)
        follows = (
            (np.diff(chosen) == 1)
            & (page[1:] == page[:-1])
            & (page[1:] != 0)
            & (split[1:] == split[:-1])
            & (dataset_column[1:] == dataset_column[:-1])
            & (order[:-1] >= 0)
            & (np.diff(order) == 1)
        )
        sequence = np.concatenate([[0], np.cumsum(~follows)]) if len(chosen) else np.zeros(0, dtype=np.int64)
        long = np.bincount(sequence)[sequence] >= settings.min_lines if len(chosen) else sequence > 0
        self.samples = chosen[long]
        if len(self.samples) == 0:
            raise ValueError(f"no page has {settings.min_lines} consecutive selected lines")
        self.sequence = sequence[long]
        self.widths = input_widths(
            index["width"][self.samples], index["height"][self.samples], settings.line_height
        )
        self.ends = np.cumsum(self.widths)

    def _draw(self, rng: np.random.Generator) -> tuple[list[int], float]:
        """The samples a window may need and its start as a fraction of the first one."""
        column = int(rng.integers(0, self.ends[-1]))
        first = int(np.searchsorted(self.ends, column, side="right"))
        start = (column - (self.ends[first] - self.widths[first])) / self.widths[first]
        # Half of the windows start with a line start, which would otherwise be rare.
        if rng.random() < 0.5:
            start = 0.0
        needed, columns = first, -start * self.widths[first]
        # Augmentation may narrow lines: read as many lines as twice the window's width holds.
        reach = self.settings.width * (2 if self.augment is not None else 1)
        # Also skip over the first line, in case it has no cut after the start.
        while needed < len(self.samples) and self.sequence[needed] == self.sequence[first]:
            if columns >= reach + (self.widths[first] if start > 0 else 0):
                break
            columns += self.widths[needed] + self.settings.gap
            needed += 1
        return self.samples[first:needed].tolist(), float(start)

    def draw(self, number: int) -> WindowDraw:
        """Window ``number`` with the reasons of its rejected attempts. RuntimeError after
        ``max_attempts`` rejections."""
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, 6, number])))
        rejected: list[str] = []
        for _ in range(self.max_attempts):
            samples, start = self._draw(rng)
            records = [self.dataset[sample] for sample in samples]
            if self.augment is not None:
                records = [self.augment(record, rng) for record in records]
            try:
                return WindowDraw(build_window(records, start, self.settings), tuple(rejected))
            except WindowRejected as error:
                rejected.append(error.reason)
        counts = {reason: rejected.count(reason) for reason in sorted(set(rejected))}
        raise RuntimeError(
            f"no acceptable window in {self.max_attempts} draws ({counts}); is the dataset aligned "
            "(pero-training data align) and opened with its alignment set?"
        )

    def __getitem__(self, number: int) -> Window:
        return self.draw(number).window


class WindowCollator:
    """Collates windows into a :class:`LineBatch` whose images are all ``settings.width`` wide: zeros from
    each sample's ``context_width`` on (batch padding, masked by the models)."""

    def __init__(
        self, settings: WindowSettings, channel_order: Literal["bgr", "rgb"] = "bgr", seed: int = 0
    ) -> None:
        self.settings, self.channel_order, self.seed = settings, channel_order, seed

    def __call__(self, windows: Sequence[Window]) -> LineBatch:
        shape = (len(windows), self.settings.line_height, self.settings.width, 3)
        images = np.zeros(shape, dtype=np.uint8)
        for row, window in enumerate(windows):
            images[row, :, : window.image.shape[1]] = window.image
        if self.channel_order == "rgb":
            images = images[..., ::-1]
        ids = tuple(window.sample_id for window in windows)
        position = getattr(windows, "number", None)  # the batch position in a training stream
        return LineBatch(
            images=torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))),
            placements=tuple(window.placement for window in windows),
            sample_ids=ids,
            texts=tuple(window.text for window in windows),
            seed=batch_seed(self.seed, ids, 1, position),
        )
