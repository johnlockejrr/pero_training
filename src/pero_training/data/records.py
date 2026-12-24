"""JSON (de)serialization of line record metadata and image encoding, shared by dataset formats."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from pero_training.contracts import (
    AlignedSpan,
    Alignment,
    AlignmentSource,
    AlignmentStatus,
    CropGeometry,
    LineRecord,
)

#: Version of the per-record metadata layout below.
RECORD_FORMAT_VERSION = 2  # 2: crop margins


def alignment_to_dict(alignment: Alignment) -> dict[str, Any]:
    return {
        "source": str(alignment.source),
        "status": str(alignment.status),
        "provenance": alignment.provenance,
        "spans": [
            [s.text_start, s.text_end, round(s.x_start, 3), round(s.x_end, 3), s.confidence]
            for s in alignment.spans
        ],
    }


def alignment_from_dict(data: dict[str, Any]) -> Alignment:
    return Alignment(
        source=AlignmentSource(data["source"]),
        status=AlignmentStatus(data["status"]),
        provenance=data.get("provenance", ""),
        spans=tuple(
            AlignedSpan(int(a), int(b), float(x0), float(x1), c) for a, b, x0, x1, c in data["spans"]
        ),
    )


def record_metadata(record: LineRecord) -> dict[str, Any]:
    """Everything of a record except its image, as a JSON-serializable dict."""
    data: dict[str, Any] = {
        "line_id": record.line_id,
        "text": record.text,
        "height": record.height,
        "width": record.width,
        "margins": list(record.margins),
        "document_id": record.document_id,
        "page_id": record.page_id,
        "page_number": record.page_number,
        "region_id": record.region_id,
        "reading_order": record.reading_order,
        "source": record.source,
        "split": record.split,
    }
    if record.geometry is not None:
        data["geometry"] = {
            "cropper": record.geometry.cropper,
            "page_width": record.geometry.page_width,
            "page_height": record.geometry.page_height,
            "transform": record.geometry.transform,
        }
    if record.alignment is not None:
        data["alignment"] = alignment_to_dict(record.alignment)
    return data


def record_from_metadata(data: dict[str, Any], image: np.ndarray) -> LineRecord:
    geometry = data.get("geometry")
    alignment = data.get("alignment")
    record = LineRecord(
        line_id=data["line_id"],
        image=image,
        text=data["text"],
        document_id=data.get("document_id"),
        page_id=data.get("page_id"),
        page_number=data.get("page_number"),
        region_id=data.get("region_id"),
        reading_order=data.get("reading_order"),
        source=data.get("source"),
        split=data.get("split"),
        geometry=CropGeometry(**geometry) if geometry else None,
        alignment=alignment_from_dict(alignment) if alignment else None,
        margins=tuple(data.get("margins", (0, 0))),
    )
    if (record.height, record.width) != (data["height"], data["width"]):
        raise ValueError(f"record {record.line_id}: image size differs from the stored metadata")
    return record


def encode_image(image: np.ndarray, image_format: str, jpeg_quality: int = 95) -> bytes:
    """Encode a BGR uint8 image as ``png`` or ``jpg``."""
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if image_format == "jpg" else []
    ok, buffer = cv2.imencode(f".{image_format}", image, params)
    if not ok:
        raise ValueError(f"cannot encode image as {image_format}")
    return bytes(buffer.tobytes())


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cannot decode image")
    return np.ascontiguousarray(image)
