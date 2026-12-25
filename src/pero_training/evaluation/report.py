"""Machine-readable evaluation results, example crops of the worst lines, prediction files and the
comparison of two evaluations.

An evaluation directory holds:

* ``metrics.json``: :func:`~pero_training.evaluation.evaluator.summarize` output;
* ``lines.jsonl``: one object per line: sample, line ID, source, raw reference and prediction, confidence,
  character and word edit counts and exactness per variant, and ``aligned`` differences (diplomatic);
* ``examples.png`` (optional): the worst lines by character errors, each crop followed by the
  reference, the prediction and the aligned differences.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from pero_training.evaluation.evaluator import Evaluation, EvaluationSettings, LineResult, Prediction
from pero_training.evaluation.metrics import aligned_errors, evaluation_text


def line_record(line: LineResult, settings: EvaluationSettings) -> dict[str, Any]:
    reference = evaluation_text(line.reference, settings.policy)
    prediction = evaluation_text(line.prediction, settings.policy)
    data: dict[str, Any] = {
        "sample": line.sample,
        "line_id": line.line_id,
        "source": line.source,
        "reference": line.reference,
        "prediction": line.prediction,
        "confidence": line.confidence,
    }
    if line.missing:
        data["missing"] = True
    for variant, score in line.scores.items():
        data[variant] = {
            "characters": [score.characters.errors, score.characters.reference],
            "words": [score.words.errors, score.words.reference],
            "exact": score.exact,
        }
    data["aligned"] = aligned_errors(reference, prediction)
    return data


def write_results(
    directory: str | Path, summary: dict[str, Any], evaluation: Evaluation, settings: EvaluationSettings
) -> None:
    """Write ``metrics.json`` and ``lines.jsonl`` into ``directory`` (created if needed)."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    (root / "metrics.json").write_text(  # first: the metrics survive a failure in the line records
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (root / "lines.jsonl").open("w", encoding="utf-8") as out:
        for line in evaluation.lines:
            out.write(json.dumps(line_record(line, settings), ensure_ascii=False) + "\n")


def worst_lines(evaluation: Evaluation, count: int, variant: str = "diplomatic") -> list[LineResult]:
    """Lines with the most character errors (ties: higher error rate first, then sample order)."""

    def key(line: LineResult) -> tuple[int, float, int]:
        characters = line.scores[variant].characters
        return (-characters.errors, -(characters.errors / max(characters.reference, 1)), line.sample)

    return [
        line for line in sorted(evaluation.lines, key=key)[:count] if line.scores[variant].characters.errors
    ]


def render_examples(
    dataset: Any,
    lines: list[LineResult],
    settings: EvaluationSettings,
    line_height: int = 48,
    font_path: str | Path | None = None,
) -> np.ndarray:
    """A BGR collage: per line its plain crop (resized to ``line_height``) above three text rows:
    reference, prediction and aligned differences."""
    import cv2

    from pero_training.augment.preview import load_font

    font = load_font(max(10, round(line_height * 0.45)), font_path)
    blocks: list[np.ndarray] = []
    for line in lines:
        record = dataset[line.sample]
        crop = record.plain_image()
        width = max(1, round(crop.shape[1] * line_height / crop.shape[0]))
        crop = cv2.resize(crop, (width, line_height), interpolation=cv2.INTER_AREA)
        reference = evaluation_text(line.reference, settings.policy)
        prediction = evaluation_text(line.prediction, settings.policy)
        rows = [
            ("REF  " + reference, (0, 110, 0)),
            ("PRED " + prediction, (170, 20, 20)),
            ("DIFF " + aligned_errors(reference, prediction), (20, 20, 170)),
        ]
        text_width = max(int(font.getlength(text)) for text, _ in rows) + 16
        block_width = max(width, text_width)
        label = Image.new("RGB", (block_width, line_height * 3), (255, 255, 255))
        draw = ImageDraw.Draw(label)
        for number, (text, colour) in enumerate(rows):
            draw.text((8, line_height * number + line_height // 2), text, font=font, fill=colour, anchor="lm")
        block = np.full((line_height * 4 + 6, block_width, 3), 255, dtype=np.uint8)
        block[:line_height, :width] = crop
        block[line_height : 4 * line_height] = np.asarray(label)[:, :, ::-1]
        block[-6:] = 160
        blocks.append(block)
    if not blocks:
        return np.full((line_height, 400, 3), 255, dtype=np.uint8)
    total_width = max(b.shape[1] for b in blocks)
    padded = [np.pad(b, ((0, 0), (0, total_width - b.shape[1]), (0, 0)), constant_values=255) for b in blocks]
    return np.concatenate(padded)


def read_predictions(path: str | Path) -> dict[str, Prediction]:
    """Predictions from a JSONL file of ``{"line_id": ..., "text": ..., "confidence": ...}`` objects
    (``confidence`` optional). Duplicate line IDs are an error."""
    predictions: dict[str, Prediction] = {}
    with Path(path).open(encoding="utf-8") as source:
        for number, raw in enumerate(source, start=1):
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
                line_id, text = entry["line_id"], entry["text"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{number}: expected a line_id and a text ({error})") from None
            if not isinstance(line_id, str):
                raise ValueError(f"{path}:{number}: line_id must be a string")
            if line_id in predictions:
                raise ValueError(f"{path}:{number}: duplicate prediction for {line_id!r}")
            try:
                predictions[line_id] = Prediction(text, entry.get("confidence"))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from None
    return predictions


def compare(first: dict[str, Any], second: dict[str, Any], variant: str = "diplomatic") -> dict[str, Any]:
    """Differences ``second - first`` of the overall and per-source metrics of two ``metrics.json``
    summaries; ``comparable`` is false unless both evaluated the same, non-empty set of lines with the same
    normalization."""

    def numbers(summary: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        metrics = summary["metrics"].get(variant)
        if metrics is None:
            raise ValueError(f"variant {variant!r} was not evaluated")
        return metrics["overall"], metrics["sources"]

    def row(x_metrics: dict[str, Any], y_metrics: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for key in ("cer", "wer", "line_accuracy", "lines"):
            x, y = x_metrics.get(key), y_metrics.get(key)
            result[key] = {"first": x, "second": y, "difference": None if x is None or y is None else y - x}
        return result

    (a_overall, a_sources), (b_overall, b_sources) = numbers(first), numbers(second)
    sources = {
        name: row(a_sources.get(name, {}), b_sources.get(name, {}))
        for name in sorted(set(a_sources) | set(b_sources))
    }
    same_lines = first.get("fingerprint") == second.get("fingerprint") and first.get("fingerprint")
    return {
        "variant": variant,
        "comparable": bool(same_lines)
        and first.get("normalization") == second.get("normalization")
        and min(first.get("evaluated", 0), second.get("evaluated", 0)) > 0,
        "fingerprints": [first.get("fingerprint"), second.get("fingerprint")],
        "overall": row(a_overall, b_overall),
        "sources": sources,
    }
