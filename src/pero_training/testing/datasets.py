"""Small synthetic datasets for tests and benchmarks (no real data needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pero_training.contracts import AlignedSpan, Alignment, AlignmentSource, AlignmentStatus, LineRecord
from pero_training.data.index import INDEX_DTYPE, write_columns
from pero_training.data.records import encode_image, record_metadata
from pero_training.data.writing import PreparedRecord


def synthetic_record(
    line_id: str,
    width: int = 40,
    height: int = 16,
    text: str = "text",
    page_id: str | None = None,
    page_number: int | None = None,
    region_id: str | None = None,
    reading_order: int | None = None,
    source: str | None = None,
    split: str | None = None,
    aligned: bool = False,
    image_format: str = "png",
    margins: tuple[int, int] = (0, 0),
) -> PreparedRecord:
    """A prepared record with a deterministic image (derived from the line ID); ``width`` and ``height``
    are the plain crop size, ``margins`` are added around it."""
    seed = sum(line_id.encode("utf-8"))
    shape = (height + 2 * margins[0], width + 2 * margins[1], 3)
    image = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    alignment = None
    if aligned and text:
        alignment = Alignment(
            AlignmentSource.SYNTHETIC,
            AlignmentStatus.ALIGNED,
            (AlignedSpan(0, len(text), 0.0, float(width)),),
        )
    record = LineRecord(
        line_id,
        image,
        text,
        document_id=page_id.split("-")[0] if page_id else None,
        page_id=page_id,
        page_number=page_number,
        region_id=region_id,
        reading_order=reading_order,
        source=source,
        split=split,
        alignment=alignment,
        margins=margins,
    )
    return record_metadata(record), encode_image(image, image_format)


def rendered_units(
    lines: int = 16,
    alphabet: str = "abcdeklmnorstx",
    height: int = 32,
    seed: int = 0,
    split: str | None = None,
    name: str = "rendered",
) -> list[tuple[str, list[PreparedRecord], dict[str, Any]]]:
    """One unit ``name`` of ``lines`` records showing random words from ``alphabet`` rendered with an
    OpenCV font (dark text on light background), for training tests that need readable images. Line IDs
    are ``<name>/lNNN``."""
    import cv2

    rng = np.random.default_rng(seed)
    records = []
    for number in range(lines):
        words = [
            "".join(rng.choice(list(alphabet), size=int(rng.integers(2, 6))))
            for _ in range(int(rng.integers(1, 4)))
        ]
        text = " ".join(words)
        scale = height / 40
        (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        image = np.full((height, width + 8, 3), 235, dtype=np.uint8)
        cv2.putText(image, text, (4, int(height * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 2)
        record = LineRecord(f"{name}/l{number:03d}", image, text, source="rendered", split=split)
        records.append((record_metadata(record), encode_image(image, "png")))
    return [(name, records, {"written": len(records)})]


def synthetic_units(
    pages: int = 6,
    lines_per_page: int = 5,
    sources: tuple[str, ...] = ("a", "b"),
    splits: tuple[str, ...] = ("train", "train", "val"),
) -> list[tuple[str, list[PreparedRecord], dict[str, Any]]]:
    """Units (one per page) of records with varied widths, text lengths, sources and splits. Documents
    have two pages; pages have regions of three lines. Every third page has crop margins."""
    units = []
    for page in range(pages):
        page_id = f"doc{page // 2}-p{page}"
        records = [
            synthetic_record(
                f"{page_id}/l{line}",
                width=12 + 7 * ((page * 5 + line * 3) % 11),
                height=12 + 2 * (line % 3),
                text="x" * (1 + (page + 2 * line) % 9),
                page_id=page_id,
                page_number=page % 2,
                region_id=f"r{line // 3}",
                reading_order=line,
                source=sources[page % len(sources)],
                split=splits[page % len(splits)],
                aligned=line % 2 == 0,
                margins=(2, 3) if page % 3 == 2 else (0, 0),
            )
            for line in range(lines_per_page)
        ]
        units.append((page_id, records, {"written": len(records)}))
    return units


def synthetic_index(path: Path, length: int, seed: int = 0) -> None:
    """Index columns of ``length`` synthetic samples (no shards), for sampler and batching benchmarks."""
    rng = np.random.default_rng(seed)
    rows = np.zeros(length, dtype=INDEX_DTYPE)
    rows["key"] = np.arange(length)
    rows["height"] = rng.integers(30, 80, length)
    rows["width"] = (rows["height"] * rng.lognormal(2.5, 0.6, length)).clip(8, 20000)
    rows["text_length"] = (rows["width"] / rows["height"] * rng.uniform(1.0, 2.5, length)).clip(1, 2000)
    rows["nfc_length"] = rows["text_length"]
    rows["source"] = rng.integers(0, 3, length)
    rows["page"] = np.arange(length) // 30 + 1
    rows["page_number"] = rows["page"] % 10
    rows["region"] = np.arange(length) // 10 + 1
    rows["line_hash"] = rng.integers(1, 2**63, length)
    write_columns(path, rows, length)
