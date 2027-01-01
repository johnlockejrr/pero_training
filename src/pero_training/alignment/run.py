"""Offline alignment of a dataset: reads lines in chunks, aligns them with a CTC model and writes an
alignment set (`pero_training.data.alignments`), resumable after the last committed chunk."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pero_training.alignment.ctc import AlignmentSettings, CtcAligner, LineAlignment
from pero_training.alignment.frames import FrameSource
from pero_training.alignment.screen import SCREEN_VERSION, ScreenSettings
from pero_training.augment.pixel import model_input
from pero_training.contracts import Alignment, AlignmentSource, AlignmentStatus
from pero_training.data.alignments import AlignmentWriter
from pero_training.data.batching import BatchLimits, DynamicBatchSampler, LineCollator, line_loader
from pero_training.data.records import alignment_to_dict

logger = logging.getLogger("pero_training.alignment")

TOO_WIDE = "too_wide"  # the line alone exceeds the batch limits


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:32]


def _entry(line_id: str, line: LineAlignment) -> dict[str, Any]:
    return {"line_id": line_id, "alignment": alignment_to_dict(line.alignment), "report": line.report()}


def _stats(lines: list[LineAlignment], seconds: float) -> dict[str, Any]:
    statuses = Counter(str(line.alignment.status) for line in lines)
    reasons = Counter(line.reason for line in lines if line.reason is not None)
    verdicts = Counter(line.screening.verdict for line in lines if line.screening is not None)
    drops = Counter(
        line.screening.reason for line in lines if line.screening is not None and line.screening.reason
    )
    cers = [line.cer for line in lines if line.cer is not None]
    return {
        "statuses": dict(statuses),
        "reasons": dict(reasons),
        "verdicts": dict(verdicts),
        "drop_reasons": dict(drops),
        "cer_sum": round(float(sum(cers)), 4),
        "cer_lines": len(cers),
        "unsupported_units": sum(line.unsupported for line in lines),
        "dropped_spans": sum(line.dropped for line in lines),
        "outside_units": sum(line.outside for line in lines),
        "seconds": round(seconds, 3),
    }


def summarize(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals of the chunk statistics of a run."""
    statuses: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    verdicts: Counter[str] = Counter()
    drops: Counter[str] = Counter()
    lines = cer_lines = unsupported = dropped = outside = 0
    cer_sum = seconds = 0.0
    for chunk in chunks:
        lines += chunk["count"]
        statuses.update(chunk["statuses"])
        reasons.update(chunk["reasons"])
        verdicts.update(chunk.get("verdicts", {}))
        drops.update(chunk.get("drop_reasons", {}))
        cer_sum += chunk["cer_sum"]
        cer_lines += chunk["cer_lines"]
        unsupported += chunk["unsupported_units"]
        dropped += chunk["dropped_spans"]
        outside += chunk["outside_units"]
        seconds += chunk["seconds"]
    return {
        "lines": lines,
        "statuses": dict(sorted(statuses.items())),
        "failure_reasons": dict(sorted(reasons.items())),
        "screen_verdicts": dict(sorted(verdicts.items())),
        "screen_drop_reasons": dict(sorted(drops.items())),
        "mean_line_cer": round(cer_sum / cer_lines, 4) if cer_lines else None,
        "unsupported_units": unsupported,
        "dropped_spans": dropped,
        "outside_units": outside,
        "seconds": round(seconds, 2),
        "lines_per_second": round(lines / seconds, 1) if seconds else None,
    }


def align_dataset(
    dataset: Any,
    frames: FrameSource,
    output: str | Path,
    samples: np.ndarray,
    settings: AlignmentSettings | None = None,
    screen: ScreenSettings | None = None,
    max_pixels: int = 4_000_000,
    max_samples: int = 128,
    chunk_lines: int = 10_000,
    workers: int = 0,
    resume: bool = False,
    selection: dict[str, Any] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Align ``samples`` of ``dataset`` with ``frames`` into the alignment set ``output``; returns the
    summary stored in its ``alignments.json``. ``selection`` describes how ``samples`` were chosen. A
    resumed run must repeat the settings: the model (provenance, characters), quality limits, batching
    and chunking, and the exact samples in order (their digest)."""
    settings = settings or AlignmentSettings()
    screen = screen or ScreenSettings()
    aligner = CtcAligner(
        frames.characters, frames.normalization, frames.line_height, frames.provenance, settings, screen
    )
    samples = np.asarray(samples, dtype=np.int64)
    limits = BatchLimits(line_height=frames.line_height, max_samples=max_samples, max_pixels=max_pixels)
    writer = AlignmentWriter(
        output,
        dataset,
        {
            "aligner": aligner.provenance,
            "characters": len(frames.characters),
            "characters_digest": _digest(json.dumps(list(frames.characters), ensure_ascii=False).encode()),
            "normalization": str(frames.normalization),
            "line_height": frames.line_height,
            "quality": {
                "max_cer": settings.max_cer,
                "max_unsupported": settings.max_unsupported,
                "min_confidence": settings.min_confidence,
                "edge_margin": settings.edge_margin,
            },
            "screen": {"version": SCREEN_VERSION, **screen.to_dict()},
            "selection": selection or {},
            "lines": len(samples),
            "samples_digest": _digest(np.ascontiguousarray(samples, dtype="<i8").tobytes()),
            "chunk_lines": chunk_lines,
            "max_pixels": max_pixels,
            "max_samples": max_samples,
        },
        resume,
    )
    completed = writer.completed_chunks()
    collate = LineCollator(frames.line_height, frames.channel_order)  # type: ignore[arg-type]
    chunks = range(0, len(samples), chunk_lines)
    for number, first in enumerate(chunks):
        if number in completed:
            continue
        begin = time.perf_counter()
        chunk = samples[first : first + chunk_lines]
        fits = limits.fits_alone(dataset.index, chunk)
        entries: list[tuple[int, dict[str, Any]]] = []
        lines: list[LineAlignment] = []
        for sample in chunk[~fits]:
            failed = LineAlignment(
                Alignment(AlignmentSource.CTC, AlignmentStatus.FAILED, (), aligner.provenance),
                TOO_WIDE,
                "",
                None,
                None,
                0,
                0,
            )
            entries.append((int(sample), _entry(dataset.metadata(int(sample))["line_id"], failed)))
            lines.append(failed)
        sampler = DynamicBatchSampler(dataset.index, chunk[fits], limits, shuffle=False)
        loader = line_loader(
            dataset, sampler, collate, workers=workers, pin_memory=frames.device.type == "cuda"
        )
        for batch_samples, batch in zip(sampler.batches(), loader, strict=True):
            batch = model_input(batch, frames.device)
            with torch.inference_mode():
                aligned = aligner.align(frames(batch), batch.texts, batch.placements)
            for sample, line_id, line in zip(batch_samples, batch.sample_ids, aligned, strict=True):
                entries.append((int(sample), _entry(line_id, line)))
                lines.append(line)
        entries.sort(key=lambda item: item[0])
        writer.write_chunk(number, entries, _stats(lines, time.perf_counter() - begin))
        if progress is not None:
            progress(min(first + chunk_lines, len(samples)), len(samples))
    summary = summarize(list(writer.chunk_stats()))
    writer.close({"summary": summary})
    return summary
