"""Reading of ALTO XML annotations (any ALTO version; namespaces are ignored) into the structures of
:mod:`pero_training.prepare.page_xml`.

Read: the image file name (``Description/sourceImageInformation/fileName``), the page size (0 when the
optional ``WIDTH``/``HEIGHT`` are missing, which skips the size check), and the text lines in document order
with their block, baseline, polygon and text. ALTO has no line heights: the cropper estimates them from the
polygon, as for PAGE lines without ``heights_v2``. Word boxes (``String`` geometry) are not read: they are
often automatic, and would be taken as alignment geometry.

* ``BASELINE`` is a point list (``"x y x y ..."`` or ``"x,y x,y ..."``, ALTO 4.2 and eScriptorium) or a single
  y value (older ALTO), which spans the line box horizontally.
* The polygon is ``Shape/Polygon``; without it, the line box (``HPOS``, ``VPOS``, ``WIDTH``, ``HEIGHT``).
* The text joins the ``CONTENT`` of ``String`` and ``HYP`` children; an ``SP`` is a space, and separate
  ``String`` elements without an ``SP`` between them are joined by a space as well. A soft hyphen (U+00AD),
  which some files store in ``HYP`` and which would be invisible in the text, becomes ``-``.
* A file with more than one ``Page`` raises :class:`~pero_training.prepare.page_xml.PageXmlError`: only one
  page image belongs to an annotation here.
* Only pixel coordinates are supported: ``MeasurementUnit`` ``pixel`` or missing (most files in practice;
  the ALTO default would be ``mm10``). Other units raise
  :class:`~pero_training.prepare.page_xml.PageXmlError`.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np

from pero_training.prepare.page_xml import LineAnnotation, PageAnnotation, PageXmlError

SOFT_HYPHEN = "\u00ad"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find(element: ET.Element, name: str) -> ET.Element | None:
    return next((e for e in element.iter() if _local(e.tag) == name), None)


def _numbers(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    try:
        values = [float(v) for v in re.split(r"[\s,]+", raw.strip()) if v]
    except ValueError:
        return None
    return values if values and all(np.isfinite(values)) else None


def _box(element: ET.Element) -> tuple[float, float, float, float] | None:
    """``HPOS``, ``VPOS``, ``WIDTH``, ``HEIGHT`` of an element; None if missing or malformed."""
    values = [_numbers(element.get(key)) for key in ("HPOS", "VPOS", "WIDTH", "HEIGHT")]
    if any(v is None or len(v) != 1 for v in values):
        return None
    x, y, w, h = (v[0] for v in values if v is not None)
    return (x, y, w, h) if w > 0 and h > 0 else None


def _box_polygon(box: tuple[float, float, float, float] | None) -> np.ndarray | None:
    if box is None:
        return None
    x, y, w, h = box
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)


def _points(raw: str | None) -> np.ndarray | None:
    values = _numbers(raw)
    if values is None or len(values) < 2 or len(values) % 2:
        return None
    return np.array(values, dtype=np.float64).reshape(-1, 2)


def _baseline(line: ET.Element, box: tuple[float, float, float, float] | None) -> np.ndarray | None:
    raw = line.get("BASELINE")
    values = _numbers(raw)
    if values is None:
        return None
    if len(values) == 1:  # older ALTO: the y coordinate of a horizontal baseline across the line box
        if box is None:
            return None
        x, _, w, _ = box
        return np.array([[x, values[0]], [x + w, values[0]]], dtype=np.float64)
    points = _points(raw)
    if points is None or len(points) < 2:
        return None
    return points


def _text(line: ET.Element) -> str | None:
    parts: list[str] = []
    found = False
    for child in line:
        name = _local(child.tag)
        if name in ("String", "HYP"):
            found = True
            if parts and parts[-1] != " " and name == "String":
                parts.append(" ")
            content = child.get("CONTENT", "")
            parts.append(content.replace(SOFT_HYPHEN, "-") if name == "HYP" else content)
        elif name == "SP" and parts and parts[-1] != " ":
            parts.append(" ")
    return "".join(parts).strip() if found else None


def is_alto(root: ET.Element) -> bool:
    return _local(root.tag).lower() == "alto"


def parse_alto_root(root: ET.Element) -> PageAnnotation:
    """Parse the root element of an ALTO document."""
    unit = _find(root, "MeasurementUnit")
    if unit is not None and (unit.text or "").strip().lower() not in ("", "pixel"):
        raise PageXmlError(f"unsupported ALTO MeasurementUnit {unit.text!r} (only pixel)")
    pages = [e for e in root.iter() if _local(e.tag) == "Page"]
    if not pages:
        raise PageXmlError("no ALTO Page element")
    if len(pages) > 1:
        raise PageXmlError(f"{len(pages)} ALTO Page elements in one file (only one is supported)")
    page = pages[0]
    size = []
    for key in ("WIDTH", "HEIGHT"):  # optional in ALTO: missing is 0 (unknown), malformed is an error
        raw = page.get(key)
        value = None if raw is None else _numbers(raw)
        if raw is not None and (value is None or len(value) != 1):
            raise PageXmlError(f"invalid ALTO Page {key} {raw!r}")
        size.append(0 if value is None else int(value[0]))
    width, height = size
    file_name = _find(root, "fileName")
    image = (file_name.text or "").strip() if file_name is not None else ""

    lines: list[LineAnnotation] = []
    for block in (e for e in page.iter() if _local(e.tag) == "TextBlock"):
        for line in (c for c in block if _local(c.tag) == "TextLine"):
            box = _box(line)
            shape = next((c for c in line if _local(c.tag) == "Shape"), None)
            polygon_element = None if shape is None else _find(shape, "Polygon")
            polygon = None if polygon_element is None else _points(polygon_element.get("POINTS"))
            if polygon is not None and len(polygon) < 3:
                polygon = None
            lines.append(
                LineAnnotation(
                    line_id=line.get("ID", ""),
                    region_id=block.get("ID", ""),
                    reading_order=len(lines),
                    baseline=_baseline(line, box),
                    polygon=polygon if polygon is not None else _box_polygon(box),
                    heights=None,
                    text=_text(line),
                )
            )
    return PageAnnotation(image, width, height, tuple(lines))
