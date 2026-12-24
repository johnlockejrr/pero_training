"""Deterministic synthetic text lines with exact character positions.

By default lines are rendered with the font bundled in Pillow, so no font files or private data are
needed; that font covers ASCII only (no Czech diacritics), so pass ``font_path`` for other scripts. Text
with characters the font cannot draw is rejected instead of being rendered as empty boxes. Each
record carries a :data:`~pero_training.contracts.AlignmentSource.SYNTHETIC` alignment: one span per
grapheme-like unit (a base character with its following combining marks), positioned by the font's
advance widths. These positions are exact for the renderer and serve as ground truth in tests of
alignment, window cropping and grounding.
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


def render_line(
    text: str,
    line_id: str,
    height: int = 40,
    font_size: int = 28,
    margin: int = 6,
    document_id: str | None = None,
    reading_order: int | None = None,
    font_path: str | None = None,
) -> LineRecord:
    """Render ``text`` as a black-on-white line crop with a synthetic alignment of every unit."""
    if not text:
        raise ValueError("cannot render an empty line")
    font = load_font(font_size, font_path)
    missing = missing_glyphs(text, font)
    if missing:
        raise ValueError(f"the font cannot draw {missing!r}; pass font_path with a font that covers them")
    width = int(np.ceil(font.getlength(text))) + 2 * margin
    image = Image.new("RGB", (width, height), "white")
    ascent, descent = font.getmetrics()
    top = (height - (ascent + descent)) // 2
    ImageDraw.Draw(image).text((margin, top), text, fill="black", font=font)

    spans = tuple(
        AlignedSpan(
            text_start=start,
            text_end=end,
            x_start=margin + font.getlength(text[:start]),
            x_end=margin + font.getlength(text[:end]),
        )
        for start, end in _units(text)
    )
    alignment = Alignment(
        source=AlignmentSource.SYNTHETIC,
        status=AlignmentStatus.ALIGNED,
        spans=spans,
        provenance="pillow-default",
    )
    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    return LineRecord(
        line_id=line_id,
        image=bgr,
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
