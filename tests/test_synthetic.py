from pathlib import Path

import numpy as np
import pytest

from pero_training.contracts import AlignmentStatus
from pero_training.testing import render_line, synthetic_lines
from pero_training.testing.synthetic import CZECH_WORDS, _units, load_font, missing_glyphs

DEJAVU = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def test_deterministic() -> None:
    first, second = synthetic_lines(6, seed=3), synthetic_lines(6, seed=3)
    assert [r.text for r in first] == [r.text for r in second]
    assert all(np.array_equal(a.image, b.image) for a, b in zip(first, second, strict=True))
    assert [r.text for r in synthetic_lines(6, seed=4)] != [r.text for r in first]


def test_documents_and_order() -> None:
    records = synthetic_lines(6, lines_per_document=4)
    assert [r.reading_order for r in records] == [0, 1, 2, 3, 0, 1]
    assert len({r.document_id for r in records}) == 2


def test_alignment_covers_text_and_ink() -> None:
    record = render_line("Brno river", "x")
    assert record.alignment is not None and record.alignment.status is AlignmentStatus.ALIGNED
    ink_columns = np.flatnonzero((record.image < 128).any(axis=(0, 2)))
    spans = record.alignment.spans
    assert spans[0].x_start <= ink_columns[0] + 1
    assert spans[-1].x_end >= ink_columns[-1]


def test_rejects_text_the_font_cannot_draw() -> None:
    assert missing_glyphs("Brno řeka", load_font(28)) == "ř"
    with pytest.raises(ValueError, match="cannot draw"):
        render_line("řeka", "x")


@pytest.mark.skipif(not DEJAVU.exists(), reason="DejaVu Sans not installed")
def test_czech_with_system_font() -> None:
    records = synthetic_lines(3, words=CZECH_WORDS, font_path=str(DEJAVU))
    assert all(r.alignment is not None for r in records)


def test_units_keep_combining_marks_with_base() -> None:
    assert list(_units("e\u0301a \u0364")) == [(0, 2), (2, 3), (3, 5)]


@pytest.mark.skipif(not DEJAVU.exists(), reason="DejaVu Sans not installed")
def test_combining_marks_stay_with_base() -> None:
    record = render_line("e\u0301a", "x", font_path=str(DEJAVU))
    assert record.alignment is not None
    assert [(s.text_start, s.text_end) for s in record.alignment.spans] == [(0, 2), (2, 3)]
