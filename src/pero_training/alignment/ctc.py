"""Alignment of ground-truth transcriptions to line crops with a CTC model (docs/alignment.md).

For each line the raw transcription is normalized as the model expects (with the offset map of
`pero_training.text.normalization`) and cut into **units**: a character with its combining marks (the
normalization groups, with marks joined to their base also where the normalization keeps them apart).
``e`` + U+0301 is one unit, also when the model has separate classes for them. Each unit's symbols
become CTC labels; a symbol outside the model's characters becomes a
:data:`~pero_training.alignment.viterbi.WILDCARD`. The forced path (:func:`forced_align`) gives the frames
at which each unit is emitted, and these become an :class:`~pero_training.contracts.AlignedSpan` of the
unit's raw-text range:

* A unit's **emission** is the frame range of its labels on the path. Frame ``t`` covers input
  ``[offset + (t - ½)·stride, offset + (t + ½)·stride)``; input x maps to crop x through the sample's
  placement (horizontal scale, the engine's 32 px of padding).
* Spans **partition** the aligned part of the line: the boundary between two neighbouring units is the
  middle of the frames between their emissions (the blank frames, or the shared frame edge). The first
  span starts and the last one ends ``edge_margin`` line heights beyond their emissions (a model emits
  the first and last characters well inside their ink; 0.25 covers the ink of 99.5% of the synthetic
  test lines), clipped to the crop.
  CTC emissions are peaks, not glyph extents: a boundary is accurate to about half the gap between the
  emissions, and a model may emit a character before or after its ink. Spans are therefore suitable
  for choosing whole units for a window (with a safety margin), not as glyph boxes.
* ``confidence`` is the mean probability of a unit's labels over its emission frames (for a wildcard,
  that of the best text class).

A line is **failed** (no spans, with a reason) when its text is empty, when it needs more frames than the
model gives it, when more than ``max_unsupported`` of its units contain symbols the model lacks, or when
the model's own greedy transcription differs from the ground truth by a character error rate above
``max_cer`` and by more than one error (the transcription probably does not belong to the image, or the
model cannot read it; one error is tolerated so that short lines are not rejected for it).
Spans with a confidence below ``min_confidence`` are dropped, and so are units that the path emits only
in the padding around the line (outside the crop: the line does not show them, e.g. a character the
transcription has but the image lacks, accepted by the one-error tolerance); their text is left
uncovered (status ``partial``). A line left without spans fails. No span has zero width.
"""

from __future__ import annotations

import dataclasses
import itertools
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from rapidfuzz.distance import Levenshtein

from pero_training.alignment.screen import Screening, ScreenInput, ScreenSettings, no_path
from pero_training.alignment.viterbi import WILDCARD, AlignedPath, forced_align
from pero_training.contracts import (
    AlignedSpan,
    Alignment,
    AlignmentSource,
    AlignmentStatus,
    SamplePlacement,
    SourceSlice,
)
from pero_training.models.ctc import CtcOutput, greedy_decode
from pero_training.text.normalization import NormalizationPolicy, NormalizedText

ALIGNER_VERSION = "ctc-forced@1"


class FailureReason:
    EMPTY_TEXT = "empty_text"
    TOO_FEW_FRAMES = "too_few_frames"
    UNSUPPORTED_SYMBOLS = "unsupported_symbols"
    RECOGNITION_MISMATCH = "recognition_mismatch"
    LOW_CONFIDENCE = "low_confidence"
    OUTSIDE_CROP = "outside_crop"


@dataclass(frozen=True, slots=True)
class AlignmentSettings:
    """Quality limits of :class:`CtcAligner` (module documentation)."""

    max_cer: float = 0.3
    max_unsupported: float = 0.1
    min_confidence: float = 0.0
    edge_margin: float = 0.25

    def __post_init__(self) -> None:
        if self.max_cer < 0 or not 0 <= self.max_unsupported <= 1 or not 0 <= self.min_confidence <= 1:
            raise ValueError("max_cer must be >= 0, max_unsupported and min_confidence in [0, 1]")
        if self.edge_margin < 0:
            raise ValueError("edge_margin must be >= 0")


@dataclass(frozen=True, slots=True)
class Unit:
    """A raw-text range ``[raw_start, raw_end)`` and the CTC labels of its normalized text."""

    raw_start: int
    raw_end: int
    labels: tuple[int, ...]

    @property
    def unsupported(self) -> bool:
        return WILDCARD in self.labels


def text_units(raw: str, symbols: Callable[[str], int | None], policy: NormalizationPolicy) -> list[Unit]:
    """The units of ``raw`` (module documentation); ``symbols`` maps a normalized symbol to its label."""
    normalized = NormalizedText.from_raw(raw, policy)
    units: list[Unit] = []
    for group in range(len(normalized.raw_starts) - 1):
        piece = normalized.text[normalized.norm_starts[group] : normalized.norm_starts[group + 1]]
        labels = []
        for symbol in piece:
            label = symbols(symbol)
            labels.append(WILDCARD if label is None else label)
        start, end = normalized.raw_starts[group], normalized.raw_starts[group + 1]
        if units and piece and unicodedata.combining(piece[0]):  # a mark joins its base (identity)
            previous = units.pop()
            units.append(Unit(previous.raw_start, end, previous.labels + tuple(labels)))
        else:
            units.append(Unit(start, end, tuple(labels)))
    return units


@dataclass(frozen=True, slots=True)
class LineAlignment:
    """The alignment of one line and its diagnostics: the failure ``reason`` (None if not failed), the
    model's greedy transcription, its character error rate against the normalized ground truth, the
    forced path's mean log-probability per frame, the number of units with unsupported symbols, of
    dropped low-confidence spans and of units dropped because the path emits them outside the crop."""

    alignment: Alignment
    reason: str | None
    recognized: str
    cer: float | None
    path_score: float | None
    unsupported: int
    dropped: int
    outside: int = 0
    screening: Screening | None = None

    def report(self) -> dict[str, object]:
        report: dict[str, object] = {
            "reason": self.reason,
            "recognized": self.recognized,
            "cer": None if self.cer is None else round(self.cer, 4),
            "path_score": None if self.path_score is None else round(self.path_score, 4),
            "unsupported": self.unsupported,
            "dropped": self.dropped,
            "outside": self.outside,
        }
        if self.screening is not None:
            report["screen"] = self.screening.report()
        return report


class CtcAligner:
    """Aligns ground-truth texts with the CTC outputs of a model (module documentation).

    ``characters`` are the model's text classes in order (the blank follows them), ``normalization``
    the policy its texts were normalized with and ``line_height`` its input height. ``provenance``
    identifies the model and is stored with every alignment, prefixed with the aligner version. Every
    line is also screened (`pero_training.alignment.screen`) with ``screen``.
    """

    def __init__(
        self,
        characters: Sequence[str],
        normalization: NormalizationPolicy,
        line_height: int,
        provenance: str,
        settings: AlignmentSettings | None = None,
        screen: ScreenSettings | None = None,
    ) -> None:
        self.line_height = line_height
        self.characters = tuple(characters)
        self._ids = {symbol: index for index, symbol in enumerate(self.characters)}
        self.blank = len(self.characters)
        self.normalization = NormalizationPolicy(normalization)
        self.provenance = f"{ALIGNER_VERSION} {provenance}".strip()
        self.settings = settings or AlignmentSettings()
        self.screen = screen or ScreenSettings()
        self._spaces = [index for index, symbol in enumerate(self.characters) if symbol.isspace()]

    def units(self, raw: str) -> list[Unit]:
        return text_units(raw, self._ids.get, self.normalization)

    def align(
        self, output: CtcOutput, texts: Sequence[str], placements: Sequence[SamplePlacement]
    ) -> list[LineAlignment]:
        """Align ``texts`` (raw) to the single-line samples of ``output``, whose placements map input x
        to crop x."""
        if output.logits.shape[-1] != self.blank + 1:
            raise ValueError(
                f"the model has {output.logits.shape[-1]} classes for {len(self.characters)} characters"
            )
        log_probs = output.log_probs()
        units = [self.units(text) for text in texts]
        targets = [[label for unit in line for label in unit.labels] for line in units]
        paths = forced_align(log_probs, output.lengths, targets, self.blank)
        recognized = ["".join(self.characters[i] for i in line.ids) for line in greedy_decode(output)]
        lines = [
            self._line(output, text, line_units, path, placement, guess)
            for text, line_units, path, placement, guess in zip(
                texts, units, paths, placements, recognized, strict=True
            )
        ]
        inputs = self.screen_inputs(output, log_probs, texts, units, targets, paths, placements)
        screenings = [no_path() if item is None else item.screen(self.screen) for item in inputs]
        # Too many symbols the model lacks: the line cannot be judged, so it gets no verdict.
        return [
            line
            if line.reason == FailureReason.UNSUPPORTED_SYMBOLS
            else dataclasses.replace(line, screening=s)
            for line, s in zip(lines, screenings, strict=True)
        ]

    def screen_inputs(
        self,
        output: CtcOutput,
        log_probs: torch.Tensor,
        texts: Sequence[str],
        units: Sequence[list[Unit]],
        targets: Sequence[list[int]],
        paths: Sequence[AlignedPath | None],
        placements: Sequence[SamplePlacement],
    ) -> list[ScreenInput | None]:
        """What the screening needs of each line (None: no forced path): the per-frame regret of the
        forced paths is computed on the device, the rest on the host."""
        batch, frames, _ = log_probs.shape
        labels = torch.full((batch, frames), self.blank, dtype=torch.long)
        for row, (path, target) in enumerate(zip(paths, targets, strict=True)):
            if path is not None:
                for label, start, end in zip(target, path.starts, path.ends, strict=True):
                    labels[row, start:end] = label
        labels = labels.to(log_probs.device)
        best, greedy = log_probs.max(-1)
        best_text = log_probs[..., : self.blank].max(-1).values
        forced = log_probs.gather(-1, labels.clamp(min=0)[..., None]).squeeze(-1)
        forced = torch.where(labels == WILDCARD, best_text, forced)
        regret = (best - forced).clamp(min=0).cpu().numpy()
        ink = greedy != self.blank
        for space in self._spaces:
            ink &= greedy != space
        reads = torch.where(ink, greedy, -1).cpu().numpy()
        lengths = output.cpu_lengths().tolist()
        result: list[ScreenInput | None] = []
        for row, (text, line_units, path, placement) in enumerate(
            zip(texts, units, paths, placements, strict=True)
        ):
            if path is None or not line_units:
                result.append(None)
                continue
            emissions, spaces, ranges, unchecked = [], [], [], []
            label = 0
            for unit in line_units:
                count = len(unit.labels)
                if count == 0:
                    continue
                emissions.append((path.starts[label], path.ends[label + count - 1]))
                spaces.append(text[unit.raw_start : unit.raw_end].isspace())
                ranges.append((unit.raw_start, unit.raw_end))
                unchecked.append(unit.unsupported)
                label += count
            line_slice = placement.slices[0]

            def crop_x(frame: float, line_slice: SourceSlice = line_slice) -> float:
                return float(line_slice.input_to_crop(output.frame_to_input_x(frame)))

            length = int(lengths[row])
            result.append(
                ScreenInput(
                    regret[row, :length],
                    reads[row, :length],
                    emissions,
                    spaces,
                    ranges,
                    crop_x,
                    float(line_slice.line_width),
                    self.settings.edge_margin * self.line_height / output.stride,
                    unchecked,
                )
            )
        return result

    def _failed(self, reason: str, recognized: str, **diagnostics: object) -> LineAlignment:
        alignment = Alignment(AlignmentSource.CTC, AlignmentStatus.FAILED, (), self.provenance)
        values: dict[str, object] = {"cer": None, "path_score": None, "unsupported": 0, "dropped": 0}
        values.update(diagnostics)
        return LineAlignment(alignment, reason, recognized, **values)  # type: ignore[arg-type]

    def _line(
        self,
        output: CtcOutput,
        text: str,
        units: list[Unit],
        path: AlignedPath | None,
        placement: SamplePlacement,
        recognized: str,
    ) -> LineAlignment:
        settings = self.settings
        if not units:
            return self._failed(FailureReason.EMPTY_TEXT, recognized)
        reference = NormalizedText.from_raw(text, self.normalization).text
        errors = Levenshtein.distance(reference, recognized)
        cer = errors / len(reference)
        unsupported = sum(unit.unsupported for unit in units)
        diagnostics: dict[str, object] = {"cer": cer, "unsupported": unsupported}
        if path is None:
            return self._failed(FailureReason.TOO_FEW_FRAMES, recognized, **diagnostics)
        diagnostics["path_score"] = path.log_probability / max(path.frames, 1)
        if unsupported > settings.max_unsupported * len(units):
            return self._failed(FailureReason.UNSUPPORTED_SYMBOLS, recognized, **diagnostics)
        if cer > settings.max_cer and errors > 1:
            return self._failed(FailureReason.RECOGNITION_MISMATCH, recognized, **diagnostics)

        # Emission frames and confidence of each unit (labels are consecutive in the target).
        emissions: list[tuple[int, int, float]] = []
        label = 0
        for unit in units:
            count = len(unit.labels)
            scores = path.scores[label : label + count]
            emissions.append((path.starts[label], path.ends[label + count - 1], sum(scores) / count))
            label += count
        # Boundaries in frame coordinates: frame t spans [t - 1/2, t + 1/2).
        edge = settings.edge_margin * self.line_height / output.stride  # in frames
        boundaries = [emissions[0][0] - 0.5 - edge]
        for (_, end, _), (start, _, _) in itertools.pairwise(emissions):
            boundaries.append((end + start) / 2 - 0.5)
        boundaries.append(emissions[-1][1] - 0.5 + edge)

        line_slice = placement.slices[0]
        width = float(line_slice.line_width)

        def crop_x(frame: float) -> float:
            return float(line_slice.input_to_crop(output.frame_to_input_x(frame)))

        spans = []
        dropped = outside = 0
        for number, unit in enumerate(units):
            confidence = min(max(emissions[number][2], 0.0), 1.0)
            if confidence < settings.min_confidence:
                dropped += 1
                continue
            # A unit emitted only in the padding around the line (the path had to place text the line
            # does not show) has no position in the crop: leave its text uncovered.
            first, last = emissions[number][0], emissions[number][1]
            if crop_x(last - 0.5) <= 0.0 or crop_x(first - 0.5) >= width:
                outside += 1
                continue
            x_start = min(max(crop_x(boundaries[number]), 0.0), width)
            x_end = min(max(crop_x(boundaries[number + 1]), 0.0), width)
            if round(x_end, 3) <= round(x_start, 3):
                outside += 1
                continue
            spans.append(
                AlignedSpan(unit.raw_start, unit.raw_end, round(x_start, 3), round(x_end, 3), confidence)
            )
        diagnostics["dropped"] = dropped
        diagnostics["outside"] = outside
        if not spans:
            reason = FailureReason.OUTSIDE_CROP if outside else FailureReason.LOW_CONFIDENCE
            return self._failed(reason, recognized, **diagnostics)
        status = AlignmentStatus.PARTIAL if dropped or outside else AlignmentStatus.ALIGNED
        alignment = Alignment(AlignmentSource.CTC, status, tuple(spans), self.provenance)
        alignment.validate_for(text, line_slice.line_width)
        return LineAlignment(
            alignment,
            None,
            recognized,
            cer,
            float(diagnostics["path_score"]),  # type: ignore[arg-type]
            unsupported,
            dropped,
            outside,
        )
