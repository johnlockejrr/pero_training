"""Text comparison for OCR evaluation: evaluation text, edit counts per line and micro-averaged totals.

Definitions (see docs/evaluation.md):

* **Evaluation text** (``diplomatic``): the text normalized with the dataset policy (NFC by default),
  whitespace runs collapsed to one space and stripped at both ends. The optional ``relaxed`` variant also
  applies NFKC and case folding.
* **Characters** are Unicode code points of the evaluation text, spaces included. **Words** are the
  whitespace-separated tokens.
* Edit counts are the substitutions, deletions and insertions of a minimal Levenshtein alignment of the
  reference to the prediction. CER and WER are micro-averaged: summed edits / summed reference units. An
  empty reference contributes its insertions to the edits and nothing to the denominator; when the
  denominator is 0 the rate is undefined (``None``).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, fields

from rapidfuzz.distance import Levenshtein

from pero_training.text.normalization import NormalizationPolicy, normalize

VARIANTS = ("diplomatic", "relaxed")


def evaluation_text(text: str, policy: NormalizationPolicy, variant: str = "diplomatic") -> str:
    """``text`` as compared in ``variant`` (see the module docstring)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown evaluation variant {variant!r}")
    text = normalize(text, policy)
    if variant == "relaxed":
        text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


@dataclass(frozen=True, slots=True)
class EditCounts:
    """Edit operations of one comparison (characters or words) and the reference length."""

    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))

    @property
    def rate(self) -> float | None:
        """Errors per reference unit; None for an empty reference."""
        return self.errors / self.reference if self.reference else None


def edit_counts(reference: str | list[str], prediction: str | list[str]) -> EditCounts:
    """Edit counts of the minimal alignment of two strings (code points) or token lists."""
    counts = {"replace": 0, "delete": 0, "insert": 0}
    for op in Levenshtein.editops(reference, prediction):
        counts[op.tag] += 1
    return EditCounts(counts["replace"], counts["delete"], counts["insert"], len(reference))


@dataclass(frozen=True, slots=True)
class LineScore:
    """Comparison of one line in one variant."""

    characters: EditCounts
    words: EditCounts
    exact: bool

    @classmethod
    def compare(cls, reference: str, prediction: str) -> LineScore:
        """Compare evaluation texts (already normalized with :func:`evaluation_text`)."""
        return cls(
            edit_counts(reference, prediction),
            edit_counts(reference.split(), prediction.split()),
            reference == prediction,
        )


def aligned_errors(reference: str, prediction: str, context: int = 3) -> str:
    """A compact rendering of the differences: ``[ref→pred]`` for each changed block, with up to
    ``context`` unchanged characters around it and ``…`` for omitted text; empty if equal."""
    parts: list[str] = []
    blocks = list(Levenshtein.opcodes(reference, prediction))
    for number, block in enumerate(blocks):
        if block.tag == "equal":
            text = reference[block.src_start : block.src_end]
            first, last = number == 0, number == len(blocks) - 1
            if len(blocks) == 1:
                return ""
            if first:
                parts.append(("…" if len(text) > context else "") + text[-context:])
            elif last:
                parts.append(text[:context] + ("…" if len(text) > context else ""))
            elif len(text) > 2 * context:
                parts.append(f"{text[:context]}…{text[-context:]}")
            else:
                parts.append(text)
        else:
            removed = reference[block.src_start : block.src_end]
            parts.append(f"[{removed}→{prediction[block.dest_start : block.dest_end]}]")
    return "".join(parts)


@dataclass(frozen=True, slots=True)
class Totals:
    """Micro-averaged totals over lines."""

    lines: int = 0
    exact: int = 0
    empty_references: int = 0
    characters: EditCounts = EditCounts()
    words: EditCounts = EditCounts()

    def add(self, score: LineScore) -> Totals:
        return Totals(
            self.lines + 1,
            self.exact + int(score.exact),
            self.empty_references + int(score.characters.reference == 0),
            self.characters + score.characters,
            self.words + score.words,
        )

    @classmethod
    def of(cls, scores: Iterable[LineScore]) -> Totals:
        totals = cls()
        for score in scores:
            totals = totals.add(score)
        return totals

    def metrics(self) -> dict[str, object]:
        """JSON-serializable metrics: rates, counts and the edit operations."""

        def counts(edits: EditCounts) -> dict[str, int]:
            return {
                "errors": edits.errors,
                "substitutions": edits.substitutions,
                "deletions": edits.deletions,
                "insertions": edits.insertions,
                "reference": edits.reference,
            }

        return {
            "lines": self.lines,
            "cer": self.characters.rate,
            "wer": self.words.rate,
            "line_accuracy": self.exact / self.lines if self.lines else None,
            "exact_lines": self.exact,
            "empty_references": self.empty_references,
            "characters": counts(self.characters),
            "words": counts(self.words),
        }
