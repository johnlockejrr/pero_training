"""Evaluation of a recognizer, or of precomputed predictions, on the lines of a dataset.

A recognizer is any callable that maps a model-input :class:`LineBatch` to one :class:`Prediction` per
sample, with deterministic decoding; model families wrap their checkpoints in it, so evaluation does not
depend on the trainer. Lines are read in evaluation order (:func:`evaluation_samples`: contiguous,
disjoint parts per rank, no padding), scored per line, gathered across ranks (each sample once) and
summarized with micro-averaged metrics overall and per source.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np
import torch

from pero_training.augment.pixel import model_input
from pero_training.contracts import LineBatch
from pero_training.data.batching import BatchLimits, DynamicBatchSampler, LineCollator, line_loader
from pero_training.data.sampling import evaluation_samples
from pero_training.evaluation.metrics import VARIANTS, LineScore, Totals, evaluation_text
from pero_training.text.normalization import NormalizationPolicy


@dataclass(frozen=True, slots=True)
class Prediction:
    """A recognized line: ``text`` and, where the model provides one, a line ``confidence`` in [0, 1]
    (any real number type, stored as a Python float)."""

    text: str
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError(f"prediction text must be a string, got {type(self.text).__name__}")
        try:
            self.text.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError(f"prediction text is not valid Unicode ({error.reason})") from None
        if self.confidence is not None:
            if isinstance(self.confidence, bool | str | bytes):
                raise ValueError(f"confidence must be a number, got {self.confidence!r}")
            try:
                confidence = float(self.confidence)
            except (TypeError, ValueError):
                raise ValueError(f"confidence must be a number, got {self.confidence!r}") from None
            if not 0.0 <= confidence <= 1.0:
                raise ValueError(f"confidence must lie in [0, 1], got {confidence}")
            object.__setattr__(self, "confidence", confidence)


class Recognizer(Protocol):
    def __call__(self, batch: LineBatch) -> Sequence[Prediction]: ...


@dataclass(frozen=True, slots=True)
class LineResult:
    """One evaluated line: raw reference and prediction and the scores of each variant."""

    sample: int
    line_id: str
    source: str | None
    reference: str
    prediction: str
    confidence: float | None
    scores: dict[str, LineScore]
    missing: bool = False  # no prediction was given (scored as an empty prediction)


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    """Normalization policy and the reported variants; ``diplomatic`` is always among them (aligned
    errors, examples and comparisons default to it)."""

    policy: NormalizationPolicy = NormalizationPolicy.NFC
    variants: tuple[str, ...] = ("diplomatic",)

    def __post_init__(self) -> None:
        unknown = set(self.variants) - set(VARIANTS)
        if unknown or "diplomatic" not in self.variants or len(set(self.variants)) != len(self.variants):
            raise ValueError(f"variants must be distinct, include 'diplomatic' and come from {VARIANTS}")


def score_line(
    sample: int,
    line_id: str,
    source: str | None,
    reference: str,
    prediction: Prediction,
    settings: EvaluationSettings,
    missing: bool = False,
) -> LineResult:
    scores = {
        variant: LineScore.compare(
            evaluation_text(reference, settings.policy, variant),
            evaluation_text(prediction.text, settings.policy, variant),
        )
        for variant in settings.variants
    }
    if missing:  # a missing prediction is never correct, even for an empty reference
        scores = {variant: replace(score, exact=False) for variant, score in scores.items()}
    return LineResult(
        sample, line_id, source, reference, prediction.text, prediction.confidence, scores, missing
    )


@dataclass
class Evaluation:
    """Scored lines (of this rank, or of all ranks after :func:`gather`) and run information."""

    lines: list[LineResult]
    excluded: dict[str, int] = field(default_factory=dict)
    timing: dict[str, Any] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


def fingerprint(lines: Sequence[LineResult]) -> str:
    """Identifies the evaluated lines by their IDs and raw references (order-independent), so that runs
    are compared only on identical lines and transcriptions."""
    digests = sorted(hashlib.sha256(f"{line.line_id}\0{line.reference}".encode()).digest() for line in lines)
    return hashlib.sha256(b"".join(digests)).hexdigest()[:16]


def evaluate_recognizer(
    dataset: Any,
    recognizer: Recognizer,
    samples: np.ndarray,
    limits: BatchLimits,
    device: torch.device | str = "cpu",
    channel_order: str = "bgr",
    settings: EvaluationSettings | None = None,
    workers: int = 0,
    rank: int = 0,
    world_size: int = 1,
    conditions: Mapping[str, Any] | None = None,
) -> Evaluation:
    """Evaluate ``recognizer`` on ``samples`` of ``dataset`` (the part of this rank).

    Samples that do not fit ``limits`` alone are excluded and counted (``too_large``). Timing covers the
    recognizer calls (with device synchronization) and the whole loop; peak memory is reported for CUDA.
    ``conditions`` describes what the recognizer does not report itself (e.g. checkpoint, precision) and
    is stored with the timing.
    """
    settings = settings or EvaluationSettings()
    samples = np.asarray(samples, dtype=np.int64)
    fits = limits.fits_alone(dataset.index, samples)
    selected = samples[fits]
    own = evaluation_samples(selected, rank, world_size)
    sampler = DynamicBatchSampler(dataset.index, own, limits, shuffle=False)
    device = torch.device(device)
    collate = LineCollator(limits.line_height, channel_order)  # type: ignore[arg-type]
    loader = line_loader(dataset, sampler, collate, workers=workers, pin_memory=device.type == "cuda")
    sources = dataset.sources
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    lines: list[LineResult] = []
    recognition = 0.0
    batches = 0
    start = time.perf_counter()
    for batch_samples, batch in zip(sampler.batches(), loader, strict=True):
        batch = model_input(batch, device)
        if cuda:
            torch.cuda.synchronize(device)
        begin = time.perf_counter()
        with torch.inference_mode():
            predictions = list(recognizer(batch))
        if cuda:
            torch.cuda.synchronize(device)
        recognition += time.perf_counter() - begin
        batches += 1
        if len(predictions) != batch.batch_size:
            raise ValueError(f"the recognizer returned {len(predictions)} predictions for {batch.batch_size}")
        for sample, line_id, reference, prediction in zip(
            batch_samples, batch.sample_ids, batch.texts, predictions, strict=True
        ):
            source = sources[int(dataset.index["source"][sample])]
            lines.append(score_line(int(sample), line_id, source, reference, prediction, settings))
    total = time.perf_counter() - start
    characters = sum(len(line.reference) for line in lines)
    timing: dict[str, Any] = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if cuda else "cpu",
        "batches": batches,
        "lines": len(lines),
        "recognition_seconds": round(recognition, 4),
        "total_seconds": round(total, 4),
        "lines_per_second": round(len(lines) / recognition, 2) if recognition else None,
        "characters_per_second": round(characters / recognition, 2) if recognition else None,
        "batch_limits": {k: getattr(limits, k) for k in limits.__dataclass_fields__},
        "workers": workers,
        "conditions": dict(conditions or {}),
    }
    if cuda:
        timing["peak_memory_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    return Evaluation(
        lines,
        excluded={"too_large": int((~fits).sum())},
        timing=timing,
        info={"samples": len(samples)},
    )


def evaluate_predictions(
    dataset: Any,
    predictions: Mapping[str, Prediction],
    samples: np.ndarray,
    settings: EvaluationSettings | None = None,
) -> Evaluation:
    """Score precomputed ``predictions`` (by line ID) against the references of ``samples``. A line
    without a prediction is scored as an empty prediction and counted as missing; predictions of lines
    outside ``samples`` are counted as unused."""
    settings = settings or EvaluationSettings()
    samples = np.asarray(samples, dtype=np.int64)
    lines: list[LineResult] = []
    used = 0
    for sample in samples.tolist():
        metadata = dataset.metadata(sample)
        line_id = metadata["line_id"]
        prediction = predictions.get(line_id)
        used += prediction is not None
        lines.append(
            score_line(
                sample,
                line_id,
                dataset.sources[int(dataset.index["source"][sample])],
                metadata["text"],
                prediction or Prediction(""),
                settings,
                missing=prediction is None,
            )
        )
    return Evaluation(
        lines,
        excluded={},
        info={
            "samples": len(samples),
            "missing_predictions": len(lines) - used,
            "unused_predictions": len(predictions) - used,
        },
    )


def gather(evaluation: Evaluation) -> Evaluation:
    """Collect the lines of all ranks (with ``torch.distributed`` initialized), each sample once, in
    sample order; timing becomes a list of the ranks' timings. Without distribution, sorts only."""
    lines = evaluation.lines
    timing: Any = evaluation.timing
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        parts: list[Any] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(parts, (evaluation.lines, evaluation.timing))
        lines = [line for part_lines, _ in parts for line in part_lines]
        timing = {"ranks": [part_timing for _, part_timing in parts]}
    unique = {line.sample: line for line in reversed(lines)}  # first occurrence wins
    return Evaluation(
        [unique[s] for s in sorted(unique)], dict(evaluation.excluded), timing, dict(evaluation.info)
    )


def summarize(evaluation: Evaluation, settings: EvaluationSettings) -> dict[str, Any]:
    """Metrics of each variant, overall and per source, with excluded/missing counts and run info."""
    metrics: dict[str, Any] = {}
    for variant in settings.variants:
        scores = [line.scores[variant] for line in evaluation.lines]
        per_source: dict[str, list[LineScore]] = {}
        for line, score in zip(evaluation.lines, scores, strict=True):
            per_source.setdefault(str(line.source), []).append(score)
        metrics[variant] = {
            "overall": Totals.of(scores).metrics(),
            "sources": {name: Totals.of(group).metrics() for name, group in sorted(per_source.items())},
        }
    return {
        "normalization": settings.policy.value,
        "variants": list(settings.variants),
        "evaluated": len(evaluation.lines),
        "fingerprint": fingerprint(evaluation.lines),
        "excluded": evaluation.excluded,
        **evaluation.info,
        "metrics": metrics,
        "timing": evaluation.timing,
    }
