"""Evaluation of a recognizer on multi-line windows (`pero_training.data.windows`).

A window's label is the text of the lines it shows, joined by the separator (a line break). The
prediction is split at line breaks the same way; each line is compared as evaluation text
(`pero_training.evaluation.metrics.evaluation_text`: normalized, whitespace collapsed), so line breaks
are the only structure kept. Reported, micro-averaged over windows (see docs/windows.md#evaluation):

* ``cer``: character error rate of the whole window text, line breaks included (a missing or extra break
  is one error);
* ``cer_without_breaks``: the same with line breaks replaced by spaces (reading errors only);
* ``wer``: word error rate of the window text (line breaks separate words like spaces);
* ``line_count_accuracy``: share of windows with as many predicted lines as shown lines; ``missing_breaks``
  and ``extra_breaks`` count the difference over all windows;
* ``line_cer``: character error rate of the lines of windows with the right number of lines, line by line
  (a line put into its neighbour counts as errors of both), with ``line_cer_windows``, the number of such
  windows.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from pero_training.augment.pixel import model_input
from pero_training.data.windows import PageWindows, Window, WindowCollator
from pero_training.evaluation.evaluator import Recognizer
from pero_training.evaluation.metrics import EditCounts, edit_counts, evaluation_text
from pero_training.text.normalization import NormalizationPolicy


@dataclass(frozen=True, slots=True)
class WindowResult:
    """One evaluated window: its number, ID, raw reference and prediction, and the counts of its scores."""

    number: int
    sample_id: str
    reference: str
    prediction: str
    characters: EditCounts  # whole text, line breaks included
    flat: EditCounts  # line breaks replaced by spaces
    words: EditCounts
    reference_lines: int
    predicted_lines: int
    lines: EditCounts | None  # line by line, if the numbers of lines agree


def score_window(
    number: int, sample_id: str, reference: str, prediction: str, policy: NormalizationPolicy, separator: str
) -> WindowResult:
    def lines(text: str) -> list[str]:
        return [evaluation_text(line, policy) for line in text.split(separator)]

    ours, theirs = lines(reference), lines(prediction)
    whole_reference, whole_prediction = "\n".join(ours), "\n".join(theirs)
    paired = None
    if len(ours) == len(theirs):
        paired = EditCounts()
        for a, b in zip(ours, theirs, strict=True):
            paired = paired + edit_counts(a, b)
    return WindowResult(
        number,
        sample_id,
        reference,
        prediction,
        edit_counts(whole_reference, whole_prediction),
        edit_counts(" ".join(ours), " ".join(theirs)),
        edit_counts(whole_reference.split(), whole_prediction.split()),
        len(ours),
        len(theirs),
        paired,
    )


def summarize_windows(results: Sequence[WindowResult]) -> dict[str, Any]:
    """Micro-averaged metrics of the windows (see the module docstring)."""
    characters, flat, words, paired = EditCounts(), EditCounts(), EditCounts(), EditCounts()
    agree = missing = extra = 0
    for result in results:
        characters, flat, words = characters + result.characters, flat + result.flat, words + result.words
        difference = result.predicted_lines - result.reference_lines
        missing += max(0, -difference)
        extra += max(0, difference)
        if result.lines is not None:
            agree += 1
            paired = paired + result.lines
    count = len(results)
    return {
        "windows": count,
        "lines": sum(r.reference_lines for r in results),
        "cer": characters.rate,
        "cer_without_breaks": flat.rate,
        "wer": words.rate,
        "line_count_accuracy": agree / count if count else None,
        "missing_breaks": missing,
        "extra_breaks": extra,
        "line_cer": paired.rate,
        "line_cer_windows": agree,
        "exact_windows": sum(r.characters.errors == 0 for r in results),
    }


def draw_windows(
    windows: PageWindows, count: int, rank: int = 0, world_size: int = 1
) -> list[tuple[int, Window]]:
    """Windows ``0 .. count-1`` (this rank's contiguous part) with their numbers."""
    per_rank = -(-count // world_size)
    numbers = range(rank * per_rank, min(count, (rank + 1) * per_rank))
    return [(n, windows[n]) for n in numbers]


def evaluate_windows(
    recognizer: Recognizer,
    windows: Sequence[tuple[int, Window]],
    collator: WindowCollator,
    batch_size: int,
    device: torch.device | str = "cpu",
    policy: NormalizationPolicy = NormalizationPolicy.NFC,
) -> tuple[list[WindowResult], dict[str, Any]]:
    """Recognize ``windows`` (numbered) in batches of ``batch_size``; returns the scored windows and the
    timing of the recognizer calls."""
    device = torch.device(device)
    cuda = device.type == "cuda"
    separator = collator.settings.separator
    results: list[WindowResult] = []
    recognition = 0.0
    for first in range(0, len(windows), batch_size):
        part = windows[first : first + batch_size]
        batch = model_input(collator([window for _, window in part]), device)
        if cuda:
            torch.cuda.synchronize(device)
        begin = time.perf_counter()
        with torch.inference_mode():
            predictions = list(recognizer(batch))
        if cuda:
            torch.cuda.synchronize(device)
        recognition += time.perf_counter() - begin
        for (number, window), prediction in zip(part, predictions, strict=True):
            results.append(
                score_window(number, window.sample_id, window.text, prediction.text, policy, separator)
            )
    timing = {
        "recognition_seconds": round(recognition, 4),
        "windows_per_second": round(len(results) / recognition, 2) if recognition else None,
    }
    return results, timing


def gather_windows(results: list[WindowResult]) -> list[WindowResult]:
    """The results of all ranks (with ``torch.distributed`` initialized), by window number."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        parts: list[Any] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(parts, results)
        results = [result for part in parts for result in part]
    return sorted(results, key=lambda result: result.number)


def window_record(result: WindowResult) -> dict[str, Any]:
    """A JSON-serializable record of one window (for ``windows.jsonl``)."""
    return {
        "number": result.number,
        "sample_id": result.sample_id,
        "reference": result.reference,
        "prediction": result.prediction,
        "errors": result.characters.errors,
        "characters": result.characters.reference,
        "reference_lines": result.reference_lines,
        "predicted_lines": result.predicted_lines,
    }
