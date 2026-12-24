from pathlib import Path

import numpy as np
import pytest

from pero_training.contracts import AlignmentStatus, LineRecord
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


def ink_columns(record: LineRecord) -> np.ndarray:
    return np.asarray((record.image < 255).any(axis=(0, 2)))


def assert_exact_spans(record: LineRecord) -> None:
    """Declared semantics: visible units are tight around their ink, spaces are blank, no ink elsewhere."""
    assert record.alignment is not None and record.alignment.status is AlignmentStatus.ALIGNED
    ink = ink_columns(record)
    covered = np.zeros_like(ink)
    for span in record.alignment.spans:
        start, end = int(span.x_start), int(span.x_end)
        assert (start, end) == (span.x_start, span.x_end)
        unit = record.text[span.text_start : span.text_end]
        if unit.isspace():
            assert not ink[start:end].any(), f"ink inside space span {span}"
        else:
            assert ink[start] and ink[end - 1], f"span of {unit!r} is not tight: {span}"
            covered[start:end] = True
    assert not (ink & ~covered).any(), "ink outside visible unit spans"


@pytest.mark.parametrize("text", ["Brno river 1848", "AV", "j", "fi ff, Ty."])
def test_spans_are_exact_ink_extents(text: str) -> None:
    assert_exact_spans(render_line(text, "x"))


@pytest.mark.skipif(not DEJAVU.exists(), reason="DejaVu Sans not installed")
@pytest.mark.parametrize("text", ["j", "AV", "fjord", "Šťastný účet", "e\u0301j"])
def test_spans_are_exact_with_overhanging_glyphs(text: str) -> None:
    assert_exact_spans(render_line(text, "x", font_path=str(DEJAVU)))


def test_unit_matches_isolated_rendering() -> None:
    record = render_line("AV", "x")
    alone = render_line("V", "y")
    assert record.alignment is not None and alone.alignment is not None
    second, single = record.alignment.spans[1], alone.alignment.spans[0]
    assert second.x_end - second.x_start == single.x_end - single.x_start
    assert np.array_equal(
        record.image[:, int(second.x_start) : int(second.x_end)],
        alone.image[:, int(single.x_start) : int(single.x_end)],
    )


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
