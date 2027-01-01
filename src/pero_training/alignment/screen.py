"""Screening of transcriptions with the CTC forced alignment (docs/alignment.md#screening).

For each frame the **regret** is how much less probable the forced path (the reference text) is than
the model's best class: ``max_c log p(c) - log p(forced)``, never negative. A wildcard (a symbol the model
lacks) scores as the best text class, so its units cannot be judged: they are *unchecked* and count
neither as bad nor as good characters. (Lines with too many of them fail the alignment as
``unsupported_symbols`` and get no verdict at all.)

The decision is made on characters, so that isolated disagreements (a model error, a transcription
convention such as the long s the model reads as ``s``) are tolerated and only dense ones count:

* every non-space, checked unit of the reference is a character at its best frame (the lowest regret among its
  emission frames); it is **bad** when even that regret exceeds ``threshold`` (nats);
* every stretch of frames the model reads as one character other than a space, where the regret of
  every frame exceeds ``threshold`` and no reference character has its best frame, is an **extra**
  character, always bad: text the image shows but the reference lacks (the path puts blanks there, or
  keeps a neighbouring label over it).

In the characters ordered by frame, any ``window`` consecutive ones with at least ``min_bad`` bad mark
the characters from their first to their last bad one; marked characters in a row form a **bad run**
(a line with fewer characters than ``window`` needs proportionally fewer). So a wrong, inserted or
missing word makes a run; a single wrong character does not. A run is at the start of the line when no
reference character is emitted completely before it, and at the end when none is emitted completely
after it. The verdict:

* ``keep``: no bad run;
* ``trim``: bad runs only at the ends. The line is cut at a word boundary: the kept text starts after a
  whitespace unit that follows every unit ending inside or before a run at the start, and ends before
  one that precedes every unit starting inside or after a run at the end (a unit only reaching into a
  run is kept: the path may stay on a label over text the reference lacks, as cheaply as on a blank).
  When a run touches no unit, the image shows text beyond the reference and only the crop is cut. The
  crop is cut halfway between the last kept emission and the nearest ink the model reads beyond it (not
  a space), but at least ``edge`` frames beyond the emission (emissions lie inside the ink) unless the
  model reads ink closer than that. Removed units do not count as ink: the path may place text the image
  lacks right behind the kept text. The verdict is ``drop`` instead when less than ``min_kept`` of the
  reference's characters remain;
* ``drop``: a bad run inside the line, a run spanning the whole line, or no forced path at all.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

SCREEN_VERSION = "ctc-regret@1"


class Verdict:
    KEEP = "keep"
    TRIM = "trim"
    DROP = "drop"


class DropReason:
    NO_PATH = "no_path"  # empty text, or more characters than the line has frames
    INNER_ERROR = "inner_error"
    WHOLE_LINE = "whole_line"
    TOO_MUCH_TRIMMED = "too_much_trimmed"
    NO_WORD_BOUNDARY = "no_word_boundary"


@dataclass(frozen=True, slots=True)
class ScreenSettings:
    """Limits of the screening (module documentation)."""

    threshold: float = 5.0
    window: int = 5
    min_bad: int = 3
    min_kept: float = 0.5

    def __post_init__(self) -> None:
        if self.threshold <= 0 or not 1 <= self.min_bad <= self.window or not 0 <= self.min_kept <= 1:
            raise ValueError("threshold must be > 0, 1 <= min_bad <= window, min_kept in [0, 1]")

    def to_dict(self) -> dict[str, float]:
        return {
            "threshold": self.threshold,
            "window": self.window,
            "min_bad": self.min_bad,
            "min_kept": self.min_kept,
        }


@dataclass(frozen=True, slots=True)
class Screening:
    """The verdict of one line. For ``trim``, ``text_range`` is the raw-text range to keep and
    ``x_range`` the plain-crop columns; ``runs`` are the bad runs in crop x with their numbers of bad
    characters, and ``peak`` the largest share of bad characters in a window."""

    verdict: str
    reason: str | None = None
    text_range: tuple[int, int] | None = None
    x_range: tuple[float, float] | None = None
    runs: tuple[tuple[float, float, float], ...] = ()
    peak: float | None = None

    def report(self) -> dict[str, object]:
        return {
            "verdict": self.verdict,
            "reason": self.reason,
            "text_range": None if self.text_range is None else list(self.text_range),
            "x_range": None if self.x_range is None else [round(x, 2) for x in self.x_range],
            "runs": [[round(a, 1), round(b, 1), int(n)] for a, b, n in self.runs],
            "peak": None if self.peak is None else round(self.peak, 3),
        }


def no_path() -> Screening:
    return Screening(Verdict.DROP, DropReason.NO_PATH)


def characters(
    regret: np.ndarray,
    reads: np.ndarray,
    emissions: Sequence[tuple[int, int]],
    letters: Sequence[int],
    threshold: float,
    unchecked: Sequence[bool] | None = None,
) -> list[tuple[int, int, bool]]:
    """The characters of a line (module documentation) ordered by frame: ``(start, end, bad)`` frames.
    Unchecked units are left out, but no extra character is found at their frames."""
    result = []
    best_frames = set()
    for u in letters:
        start, end = emissions[u]
        best = start + int(np.argmin(regret[start:end]))
        best_frames.add(best)
        if unchecked is not None and unchecked[u]:
            best_frames.update(range(start, end))
            continue
        result.append((best, best + 1, bool(regret[best] > threshold)))
    frame = 0
    while frame < len(reads):
        if reads[frame] < 0:
            frame += 1
            continue
        end = frame + 1
        while end < len(reads) and reads[end] == reads[frame]:
            end += 1
        if regret[frame:end].min() > threshold and not any(frame <= f < end for f in best_frames):
            result.append((frame, end, True))
        frame = end
    result.sort()
    return result


def bad_runs(flags: Sequence[bool], window: int, min_bad: int) -> tuple[list[tuple[int, int]], float]:
    """Runs ``[first, last]`` of marked characters (module documentation) and the largest share of bad
    characters in a window."""
    count = len(flags)
    if count == 0:
        return [], 0.0
    size = min(window, count)
    needed = max(1, math.ceil(min_bad * size / window))
    bad = np.asarray(flags, dtype=bool)
    marked = np.zeros(count, dtype=bool)
    peak = 0
    for first in range(count - size + 1):
        inside = np.flatnonzero(bad[first : first + size])
        peak = max(peak, len(inside))
        if len(inside) >= needed:
            marked[first + inside[0] : first + inside[-1] + 1] = True
    padded = np.concatenate([[False], marked, [False]])
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(changes[::2], changes[1::2], strict=True)], peak / size


def screen_line(
    regret: np.ndarray,
    reads: np.ndarray,
    emissions: Sequence[tuple[int, int]],
    spaces: Sequence[bool],
    text_ranges: Sequence[tuple[int, int]],
    crop_x: Callable[[float], float],
    width: float,
    settings: ScreenSettings,
    edge: float = 0.0,
    unchecked: Sequence[bool] | None = None,
) -> Screening:
    """Screen one line.

    ``regret`` and ``reads`` are per valid frame: ``reads`` is the class the model reads, or -1 for the
    blank and spaces. ``emissions`` are the frames ``[start, end)`` at which each unit is emitted,
    ``spaces`` tells the whitespace units and ``text_ranges`` their raw-text ranges. ``crop_x`` maps a
    frame position to plain-crop x and ``width`` is the plain-crop width. ``edge`` is the least distance
    in frames between a cut and the last kept emission, ``unchecked`` tells units the model cannot
    judge (wildcards)."""
    letters = [number for number, space in enumerate(spaces) if not space]
    chars = characters(regret, reads, emissions, letters, settings.threshold, unchecked)
    marked, peak = bad_runs([bad for _, _, bad in chars], settings.window, settings.min_bad)
    runs = [(chars[a][0], max(end for _, end, _ in chars[a : b + 1])) for a, b in marked]
    counts = [sum(bad for _, _, bad in chars[a : b + 1]) for a, b in marked]
    if not runs:
        return Screening(Verdict.KEEP, peak=peak)

    def clip(x: float) -> float:
        return min(max(x, 0.0), width)

    found = tuple(
        (clip(crop_x(a - 0.5)), clip(crop_x(b - 0.5)), float(n))
        for (a, b), n in zip(runs, counts, strict=True)
    )
    if not letters:
        return Screening(Verdict.DROP, DropReason.WHOLE_LINE, runs=found, peak=peak)
    leading_end = trailing_start = None
    for a, b in runs:
        before = any(emissions[u][1] <= a for u in letters)  # a character emitted completely before
        after = any(emissions[u][0] >= b for u in letters)
        if before and after:
            return Screening(Verdict.DROP, DropReason.INNER_ERROR, runs=found, peak=peak)
        if not before and not after:
            return Screening(Verdict.DROP, DropReason.WHOLE_LINE, runs=found, peak=peak)
        if not before:
            leading_end = b if leading_end is None else max(leading_end, b)
        else:
            trailing_start = a if trailing_start is None else min(trailing_start, a)

    units = len(spaces)
    first, last = 0, units - 1
    if leading_end is not None:
        # The first letter after a space, where the space starts after every unit the runs touch.
        # Units that end inside or before the run (the path may keep a label on the frames of text the
        # reference lacks, so a unit reaching into a run is not necessarily wrong).
        touched = max((u for u in range(units) if emissions[u][1] <= leading_end), default=-1)
        # No unit touched: the image shows text before the reference; only the crop is cut.
        candidates = [0] if touched < 0 else []
        candidates += [u for u in range(1, units) if spaces[u - 1] and not spaces[u] and u - 1 > touched]
        if not candidates:
            return Screening(Verdict.DROP, DropReason.NO_WORD_BOUNDARY, runs=found, peak=peak)
        first = candidates[0]
    if trailing_start is not None:
        touched = min((u for u in range(units) if emissions[u][0] >= trailing_start), default=units)
        candidates = [u for u in range(units - 1) if spaces[u + 1] and not spaces[u] and u + 1 < touched]
        candidates += [units - 1] if touched >= units else []
        if not candidates:
            return Screening(Verdict.DROP, DropReason.NO_WORD_BOUNDARY, runs=found, peak=peak)
        last = candidates[-1]
    kept = sum(1 for u in letters if first <= u <= last)
    if first > last or kept < settings.min_kept * len(letters):
        return Screening(Verdict.DROP, DropReason.TOO_MUCH_TRIMMED, runs=found, peak=peak)

    # Ink is only what the model reads: removed units may be placed where the image shows nothing.
    ink_frames = reads >= 0
    x_start, x_end = 0.0, width
    if leading_end is not None:
        begin = max(emissions[first][0], leading_end)  # the first kept emission frame
        previous = np.flatnonzero(ink_frames[:begin])
        if len(previous):
            ink = float(previous[-1])
            cut = max(ink + 0.5, min((ink + begin) / 2, begin - 0.5 - edge))
            x_start = clip(crop_x(cut))
    if trailing_start is not None:
        end = min(emissions[last][1], trailing_start) - 1  # the last kept emission frame
        following = np.flatnonzero(ink_frames[end + 1 :])
        if len(following):
            ink = float(end + 1 + following[0])
            cut = min(ink - 0.5, max((end + ink) / 2, end + 0.5 + edge))
            x_end = clip(crop_x(cut))
    if x_end - x_start < 1.0:
        return Screening(Verdict.DROP, DropReason.TOO_MUCH_TRIMMED, runs=found, peak=peak)
    text_range = (text_ranges[first][0], text_ranges[last][1])
    return Screening(Verdict.TRIM, None, text_range, (x_start, x_end), found, peak)


@dataclass(frozen=True, slots=True)
class ScreenInput:
    """What :func:`screen_line` needs of one line, independent of the settings (see its arguments)."""

    regret: np.ndarray
    reads: np.ndarray
    emissions: Sequence[tuple[int, int]]
    spaces: Sequence[bool]
    text_ranges: Sequence[tuple[int, int]]
    crop_x: Callable[[float], float]
    width: float
    edge: float = 0.0
    unchecked: Sequence[bool] | None = None

    def screen(self, settings: ScreenSettings) -> Screening:
        return screen_line(
            self.regret, self.reads, self.emissions, self.spaces, self.text_ranges, self.crop_x, self.width,
            settings, self.edge, self.unchecked,
        )  # fmt: skip
