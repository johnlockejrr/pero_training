"""Unicode normalization with an exact offset mapping back to the raw text.

Raw transcriptions are stored unchanged. Training and evaluation work on normalized text, and every
position in normalized text must map back to raw text (alignments, window cropping and grounding use raw
offsets). Normalization can merge characters (``e`` + combining acute → ``é``), split them (U+0344 → two
marks) and reorder combining marks, so the mapping is defined on **groups**: the raw text is cut into the
smallest consecutive pieces that normalize independently, and each piece maps to one piece of normalized
text. Offsets inside a group have no exact counterpart; mapping a span expands it to whole groups.

Supported policies: ``nfc`` (default) and ``identity``. Others are added only when needed (decision 0003:
NFKC would change symbols that existing PERO models output).
"""

from __future__ import annotations

import bisect
import enum
import unicodedata
from dataclasses import dataclass


class NormalizationPolicy(enum.StrEnum):
    NFC = "nfc"
    IDENTITY = "identity"


def normalize(text: str, policy: NormalizationPolicy) -> str:
    if policy is NormalizationPolicy.IDENTITY:
        return text
    return unicodedata.normalize("NFC", text)


def _segments(text: str) -> list[int]:
    """Start offsets of candidate segments: a character with combining class 0 and its non-starters."""
    starts = [0] if text else []
    starts.extend(i for i in range(1, len(text)) if unicodedata.combining(text[i]) == 0)
    return starts


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """``text`` normalized from ``raw`` under ``policy``, with group boundaries in both texts.

    ``raw_starts[k]``/``norm_starts[k]`` are the start offsets of group ``k``; both lists end with the
    total lengths, so group ``k`` is ``raw[raw_starts[k]:raw_starts[k+1]]`` ↔
    ``text[norm_starts[k]:norm_starts[k+1]]``.
    """

    raw: str
    text: str
    policy: NormalizationPolicy
    raw_starts: tuple[int, ...]
    norm_starts: tuple[int, ...]

    @classmethod
    def from_raw(cls, raw: str, policy: NormalizationPolicy = NormalizationPolicy.NFC) -> NormalizedText:
        if policy is NormalizationPolicy.IDENTITY or not raw:
            offsets = tuple(range(len(raw) + 1))
            return cls(raw, raw, policy, offsets, offsets)
        # Greedily merge candidate segments until a boundary is stable: normalizing the two sides
        # separately gives the same result as normalizing them together (handles composing starters
        # such as Hangul jamo or U+0B47 U+0B3E).
        raw_starts: list[int] = []
        pieces: list[str] = []
        starts = _segments(raw)
        for start, end in zip(starts, [*starts[1:], len(raw)], strict=True):
            segment = raw[start:end]
            if pieces:
                previous_raw = raw[raw_starts[-1] : start]
                merged = normalize(previous_raw + segment, policy)
                if merged != pieces[-1] + normalize(segment, policy):
                    pieces[-1] = merged
                    continue
            raw_starts.append(start)
            pieces.append(normalize(segment, policy))
        norm_starts = [0]
        for piece in pieces:
            norm_starts.append(norm_starts[-1] + len(piece))
        text = "".join(pieces)
        if text != normalize(raw, policy):  # guard against an unexpected Unicode corner case
            raise AssertionError(f"segment-wise normalization differs for {raw!r}")
        return cls(raw, text, policy, (*raw_starts, len(raw)), tuple(norm_starts))

    def _group_of(self, starts: tuple[int, ...], offset: int) -> int:
        return bisect.bisect_right(starts, offset, hi=len(starts) - 1) - 1

    def to_raw_span(self, start: int, end: int) -> tuple[int, int]:
        """Raw span covering normalized ``[start, end)``, expanded to whole groups."""
        return self._map(start, end, self.norm_starts, self.raw_starts, len(self.text))

    def to_normalized_span(self, start: int, end: int) -> tuple[int, int]:
        """Normalized span covering raw ``[start, end)``, expanded to whole groups."""
        return self._map(start, end, self.raw_starts, self.norm_starts, len(self.raw))

    def _map(
        self, start: int, end: int, source: tuple[int, ...], target: tuple[int, ...], length: int
    ) -> tuple[int, int]:
        if not 0 <= start <= end <= length:
            raise ValueError(f"span [{start}, {end}) outside text of length {length}")
        if start == end:
            group = self._group_of(source, start)
            point = target[group] if source[group] == start else target[group + 1]
            return point, point
        first = self._group_of(source, start)
        last = self._group_of(source, end - 1)
        return target[first], target[last + 1]

    def is_raw_boundary(self, offset: int) -> bool:
        """True if raw ``offset`` lies between groups, i.e. cutting the raw text there and normalizing the
        parts separately gives the same text as normalizing the whole (safe for window text selection)."""
        index = bisect.bisect_left(self.raw_starts, offset)
        return index < len(self.raw_starts) and self.raw_starts[index] == offset
