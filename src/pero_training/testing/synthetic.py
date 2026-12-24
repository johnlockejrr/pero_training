"""Deterministic synthetic text lines with exactly known character extents.

By default lines are rendered with the font bundled in Pillow, so no font files or private data are
needed; that font covers ASCII only (no Czech diacritics), so pass ``font_path`` for other scripts. Text
with characters the font cannot draw is rejected instead of being rendered as empty boxes.

Each grapheme-like unit (a base character with its following combining marks) is rendered **separately**
and placed explicitly, so its spatial extent is known independently of font metrics:

* a visible unit's span is exactly the range of image columns containing its ink (tight: its first and
  last columns contain ink); overhangs such as the descender of ``j`` are inside the span;
* a whitespace unit's span is a blank interval of ``space_width`` columns;
* units are separated by ``letter_gap`` blank columns that belong to no span, so spans of neighbours never
  overlap and no ink lies outside the spans.

Because units are not kerned against each other, text looks slightly loosely spaced. The alignments carry
:data:`~pero_training.contracts.AlignmentSource.SYNTHETIC` and serve as exact ground truth in tests of
alignment, window cropping and grounding. Real CTC alignments are approximate and must not be judged by
the tightness these fixtures guarantee.
"""

from __future__ import annotations

import random
import unicodedata
from collections.abc import Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pero_training.contracts import AlignedSpan, Alignment, AlignmentSource, AlignmentStatus, LineRecord

#: Words drawable with Pillow's bundled font (ASCII).
DEFAULT_WORDS = tuple(
    "Brno letter chronicle town river request account den rok 1848 Praha obec list name "
    "a v na se z - , .".split()
)
#: Czech words; render them with a font that covers Czech, e.g. DejaVu Sans.
CZECH_WORDS = tuple("město řeka žádost účet Šťastný věc jméno příjmení škola dopis kronika".split())


def _units(text: str) -> Iterator[tuple[int, int]]:
    """Code point ranges of grapheme-like units: a character plus any following combining marks."""
    start = 0
    for index in range(1, len(text) + 1):
        if index == len(text) or not unicodedata.combining(text[index]):
            yield start, index
            start = index


def load_font(size: int, font_path: str | None = None) -> ImageFont.FreeTypeFont:
    """The bundled Pillow font, or a TrueType font from ``font_path``, with the basic layout engine
    (no shaping library), so that rendering and positions do not depend on optional system libraries."""
    if font_path is not None:
        return ImageFont.truetype(font_path, size=size, layout_engine=ImageFont.Layout.BASIC)
    default_font = ImageFont.load_default(size=size)
    if not isinstance(default_font, ImageFont.FreeTypeFont):  # Pillow built without FreeType
        raise RuntimeError("synthetic lines need Pillow with FreeType support")
    return default_font.font_variant(layout_engine=ImageFont.Layout.BASIC)


def missing_glyphs(text: str, font: ImageFont.FreeTypeFont) -> str:
    """Characters of ``text`` (other than whitespace) that ``font`` draws as .notdef."""
    notdef = bytes(font.getmask("\U0010fffd"))
    seen = dict.fromkeys(c for c in text if not c.isspace())
    return "".join(c for c in seen if bytes(font.getmask(c)) == notdef)


def _render_unit(unit: str, font: ImageFont.FreeTypeFont, height: int, top: int) -> np.ndarray:
    """Ink coverage (uint8, 255 = full ink) of ``unit`` alone, cropped to its ink columns."""
    pad = int(font.size) * 2
    canvas = Image.new("L", (int(np.ceil(font.getlength(unit))) + 2 * pad, height), 0)
    ImageDraw.Draw(canvas).text((pad, top), unit, fill=255, font=font)
    coverage = np.asarray(canvas)
    columns = np.flatnonzero(coverage.any(axis=0))
    if columns.size == 0:
        raise ValueError(f"unit {unit!r} renders no ink within the line height")
    return coverage[:, columns[0] : columns[-1] + 1]


def render_line(
    text: str,
    line_id: str,
    height: int = 40,
    font_size: int = 28,
    margin: int = 6,
    letter_gap: int = 2,
    space_width: int | None = None,
    document_id: str | None = None,
    reading_order: int | None = None,
    font_path: str | None = None,
) -> LineRecord:
    """Render ``text`` as a black-on-white line crop with an exact alignment of every unit (see module
    docstring for the semantics of the spans)."""
    if not text:
        raise ValueError("cannot render an empty line")
    if letter_gap < 1:
        raise ValueError("letter_gap must be at least 1 so that neighbouring units stay separable")
    font = load_font(font_size, font_path)
    missing = missing_glyphs(text, font)
    if missing:
        raise ValueError(f"the font cannot draw {missing!r}; pass font_path with a font that covers them")
    if space_width is None:
        space_width = max(1, round(font_size * 0.3))
    ascent, descent = font.getmetrics()
    top = (height - (ascent + descent)) // 2

    pieces: list[np.ndarray | None] = []
    spans = []
    cursor = margin
    for start, end in _units(text):
        unit = text[start:end]
        piece = None if unit.isspace() else _render_unit(unit, font, height, top)
        width = space_width if piece is None else piece.shape[1]
        spans.append(AlignedSpan(start, end, float(cursor), float(cursor + width)))
        pieces.append(piece)
        cursor += width + letter_gap
    total_width = cursor - letter_gap + margin

    ink = np.zeros((height, total_width), dtype=np.uint8)
    for span, piece in zip(spans, pieces, strict=True):
        if piece is not None:
            ink[:, int(span.x_start) : int(span.x_end)] = piece
    gray = 255 - ink
    alignment = Alignment(
        source=AlignmentSource.SYNTHETIC,
        status=AlignmentStatus.ALIGNED,
        spans=tuple(spans),
        provenance=f"synthetic-units:{font_path or 'pillow-default'}",
    )
    return LineRecord(
        line_id=line_id,
        image=np.ascontiguousarray(np.repeat(gray[:, :, None], 3, axis=2)),
        text=text,
        document_id=document_id,
        reading_order=reading_order,
        source="synthetic",
        alignment=alignment,
    )


def synthetic_lines(
    count: int,
    seed: int = 0,
    words: tuple[str, ...] = DEFAULT_WORDS,
    min_words: int = 1,
    max_words: int = 6,
    lines_per_document: int = 4,
    font_path: str | None = None,
) -> list[LineRecord]:
    """``count`` reproducible random lines grouped into documents of ``lines_per_document`` lines."""
    rng = random.Random(seed)
    records = []
    for index in range(count):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(min_words, max_words)))
        document = index // lines_per_document
        records.append(
            render_line(
                text,
                line_id=f"synthetic-{seed}-{index:06d}",
                document_id=f"synthetic-doc-{seed}-{document:04d}",
                reading_order=index % lines_per_document,
                font_path=font_path,
            )
        )
    return records
