"""Export of a screened dataset: a new LMDB dataset without the lines the screening dropped and with the
trimmed lines cut (docs/alignment.md#screening).

* ``keep`` lines and lines the set has no verdict for (not selected for alignment, or too wide for the
  aligner: counted as ``unscreened``) are copied byte for byte.
* ``drop`` lines are left out.
* ``trim`` lines keep the raw-text range and the plain-crop columns of their verdict. The crop keeps its
  rows above and below but loses its column margins (they would show the removed text). The record's
  own alignment is dropped (its offsets no longer apply), and its geometry gets ``x_offset``: the plain
  crop columns removed at the start, so crop x + ``x_offset`` is x in the original crop.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from pero_training.data.alignments import AlignmentSet
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter
from pero_training.data.records import decode_image, encode_image

EXPORT_VERSION = "screen-export@1"


def trimmed_record(
    metadata: dict[str, Any], image: bytes, text_range: tuple[int, int], x_range: tuple[float, float]
) -> tuple[dict[str, Any], np.ndarray]:
    """Metadata and image of a trimmed line (module documentation)."""
    pixels = decode_image(image)
    rows, columns = (int(v) for v in metadata.get("margins", (0, 0)))
    plain_width = pixels.shape[1] - 2 * columns
    start = max(0, min(plain_width - 1, math.floor(x_range[0])))
    end = max(start + 1, min(plain_width, math.ceil(x_range[1])))
    cut = np.ascontiguousarray(pixels[:, columns + start : columns + end])
    text = metadata["text"][text_range[0] : text_range[1]].strip()
    if not text:
        raise ValueError(f"line {metadata['line_id']}: nothing of the text is kept")
    result = dict(metadata)
    result.update(text=text, width=int(cut.shape[1]), height=int(cut.shape[0]), margins=[rows, 0])
    result.pop("alignment", None)
    if result.get("geometry"):
        geometry = dict(result["geometry"])
        transform = dict(geometry.get("transform") or {})
        transform["x_offset"] = float(transform.get("x_offset", 0.0)) + start
        geometry["transform"] = transform
        result["geometry"] = geometry
    return result, cut


def export_screened(
    dataset: LineDataset,
    alignments: AlignmentSet,
    output: str | Path,
    chunk_lines: int = 10_000,
    jpeg_quality: int = 95,
    resume: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Write the screened copy of ``dataset`` to ``output``; returns the counts stored in its
    ``dataset.json`` (``screening``)."""
    alignments.check_dataset(dataset.content_fingerprint, len(dataset), dataset.index)
    image_format = dataset.meta.get("image_format", "jpg")
    writer = ShardedLmdbWriter(
        output,
        image_format=image_format,
        resume=resume,
        settings={
            "exported_by": EXPORT_VERSION,
            "source_dataset": dataset.content_fingerprint,
            "alignments": alignments.fingerprint(),
            "jpeg_quality": jpeg_quality,
            "chunk_lines": chunk_lines,
        },
    )
    completed = writer.completed_units()
    verdicts: dict[int, dict[str, Any]] = {}
    for sample, entry in alignments.entries():
        screen = entry["report"].get("screen")
        if screen is not None:
            verdicts[sample] = screen
    for first in range(0, len(dataset), chunk_lines):
        unit = f"lines-{first:09d}"
        if unit in completed:
            continue
        records = []
        counts: Counter[str] = Counter()
        for sample in range(first, min(first + chunk_lines, len(dataset))):
            metadata, image = dataset.raw(sample)
            screen = verdicts.get(sample)
            verdict = "unscreened" if screen is None else screen["verdict"]
            counts[verdict] += 1
            if verdict == "drop":
                counts[f"drop:{screen['reason']}"] += 1  # type: ignore[index]
                continue
            if verdict == "trim":
                assert screen is not None
                trimmed, pixels = trimmed_record(metadata, image, screen["text_range"], screen["x_range"])
                records.append((trimmed, encode_image(pixels, image_format, jpeg_quality)))
                continue
            records.append((metadata, image))
        writer.write_unit(unit, records, dict(counts))
        if progress is not None:
            progress(min(first + chunk_lines, len(dataset)), len(dataset))
    totals: Counter[str] = Counter()
    for stats in writer.unit_stats():
        totals.update({k: v for k, v in stats.items() if k not in ("unit", "records")})
    summary = {
        "exported_by": EXPORT_VERSION,
        "source_dataset": str(dataset.path),
        "alignments": str(alignments.path),
        "aligner": alignments.meta.get("settings", {}).get("aligner"),
        "screen": alignments.meta.get("settings", {}).get("screen"),
        "counts": dict(sorted(totals.items())),
    }
    writer.close({"screening": summary})
    return summary
