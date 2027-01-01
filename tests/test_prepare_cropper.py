from pathlib import Path

import cv2
import numpy as np
import pytest

from pero_training.config import CropConfig
from pero_training.contracts import AlignmentSource
from pero_training.prepare.cropper import CropError, LineCropper, estimate_heights
from pero_training.prepare.page_xml import LineAnnotation, parse_page_xml
from pero_training.testing.pages import write_page


def line(**kwargs: object) -> LineAnnotation:
    defaults: dict[str, object] = {
        "line_id": "l",
        "region_id": "r",
        "reading_order": 0,
        "baseline": np.array([[10.0, 50.0], [190.0, 50.0]]),
        "polygon": None,
        "heights": (20.0, 10.0),
        "text": "x",
    }
    return LineAnnotation(**{**defaults, **kwargs})  # type: ignore[arg-type]


def test_estimate_heights_from_polygon() -> None:
    baseline = np.array([[0.0, 50.0], [100.0, 60.0]])
    normal = np.array([-10.0, 100.0]) / np.hypot(10, 100)
    polygon = np.vstack([baseline - 20 * normal, (baseline + 8 * normal)[::-1]])
    up, down = estimate_heights(baseline, polygon)  # type: ignore[misc]
    assert up == pytest.approx(20, abs=0.01) and down == pytest.approx(8, abs=0.01)
    assert estimate_heights(baseline, polygon + 500) is None


def test_line_height_mode_follows_pero_geometry() -> None:
    cropper = LineCropper(CropConfig(height=48, vertical_scale=1.15))
    transform = cropper.transform_for(np.array([[0.0, 100.0], [200.0, 100.0]]), (30.0, 10.0))
    assert transform.baseline_row == pytest.approx(47 * 30 / 40)
    assert transform.scale == pytest.approx(47 / (40 * 1.15))
    rows = transform.crop_to_page(np.array([[0.0, 0.0], [0.0, 47.0]]))[:, 1]
    assert rows == pytest.approx([100 - 30 * 1.15, 100 + 10 * 1.15])


def test_ascender_mode_fixes_the_baseline_row() -> None:
    cropper = LineCropper(CropConfig(height=64, mode="ascender", baseline_position=0.7, top_padding=0.5))
    transform = cropper.transform_for(np.array([[0.0, 100.0], [200.0, 100.0]]), (30.0, 99.0))
    assert transform.baseline_row == pytest.approx(0.7 * 63)
    assert transform.top == pytest.approx(45.0)


def test_horizontal_padding_extends_the_baseline() -> None:
    plain = LineCropper(CropConfig()).transform_for(np.array([[50.0, 100.0], [150.0, 100.0]]), (30.0, 10.0))
    padded = LineCropper(CropConfig(horizontal_padding=0.5)).transform_for(
        np.array([[50.0, 100.0], [150.0, 100.0]]), (30.0, 10.0)
    )
    assert padded.length == pytest.approx(plain.length + 2 * 20)


def test_margins_are_relative_to_the_crop_height(tmp_path: Path) -> None:
    write_page(tmp_path, "p", ["Brno river 1848 town"])
    annotation = parse_page_xml(tmp_path / "p.xml").lines[0]
    image = cv2.imread(str(tmp_path / "p.png"))
    for height in (48, 64):
        plain = LineCropper(CropConfig(height=height)).crop(image, annotation)
        config = CropConfig(height=height, margin_vertical=0.25, margin_horizontal=0.125)
        wide = LineCropper(config).crop(image, annotation)
        rows, columns = round(0.25 * height), round(0.125 * height)
        assert (wide.transform.margin_rows, wide.transform.margin_columns) == (rows, columns)
        assert wide.image.shape[:2] == (height + 2 * rows, plain.image.shape[1] + 2 * columns)
        inner = wide.image[rows:-rows, columns:-columns].astype(int)
        assert np.abs(inner - plain.image.astype(int)).max() <= 1


def test_crop_errors_have_reasons() -> None:
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    cropper = LineCropper(CropConfig())
    with pytest.raises(CropError) as error:
        cropper.crop(image, line(baseline=None))
    assert error.value.reason == "no_baseline"
    with pytest.raises(CropError) as error:
        cropper.crop(image, line(heights=None))
    assert error.value.reason == "no_heights"
    with pytest.raises(CropError) as error:
        cropper.crop(image, line(baseline=np.array([[10.0, 50.0], [11.0, 50.0]])))
    assert error.value.reason == "too_narrow"
    with pytest.raises(CropError) as error:
        cropper.crop(image, line(baseline=np.array([[900.0, 900.0], [990.0, 900.0]])))
    assert error.value.reason == "bad_geometry"
    with pytest.raises(CropError) as error:  # tiny heights for a long baseline: beyond OpenCV's limit
        cropper.crop(image, line(baseline=np.array([[0.0, 50.0], [1500.0, 50.0]]), heights=(1.0, 0.5)))
    assert error.value.reason == "too_wide"


def test_estimated_heights_are_flagged() -> None:
    polygon = np.array([[10.0, 30.0], [190.0, 30.0], [190.0, 60.0], [10.0, 60.0]])
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    cropped = LineCropper(CropConfig()).crop(image, line(heights=None, polygon=polygon))
    assert cropped.heights_estimated and cropped.heights == pytest.approx((20.0, 10.0))


def test_word_alignment_from_page_words(tmp_path: Path) -> None:
    truth = write_page(tmp_path, "p", ["Brno river 1848"], words=True, radius=400.0)
    page = parse_page_xml(tmp_path / "p.xml")
    image = cv2.imread(str(tmp_path / "p.png"))
    annotation = page.lines[0]
    cropped = LineCropper(CropConfig(height=40, vertical_scale=1.0)).crop(image, annotation, annotation.text)
    alignment = cropped.alignment
    assert alignment is not None and alignment.source is AlignmentSource.PAGE_WORD
    assert [(s.text_start, s.text_end) for s in alignment.spans] == [(0, 4), (5, 10), (11, 15)]
    # Word extents map to the crop: the crop scale relative to the rendering is (40 - 1) / (ascent + descent).
    expected = truth[0].record.alignment
    assert expected is not None
    scale = cropped.transform.x_scale
    first_word_end = expected.spans[3].x_end * scale
    assert alignment.spans[0].x_end == pytest.approx(first_word_end, abs=1.0)


def test_words_that_do_not_spell_the_text_are_ignored(tmp_path: Path) -> None:
    write_page(tmp_path, "p", ["Brno river"], words=True)
    page = parse_page_xml(tmp_path / "p.xml")
    image = cv2.imread(str(tmp_path / "p.png"))
    cropped = LineCropper(CropConfig()).crop(image, page.lines[0], "something else")
    assert cropped.alignment is None


def word(text: str | None, x0: float, x1: float, polygon: bool = True) -> object:
    from pero_training.prepare.page_xml import WordAnnotation

    box = np.array([[x0, 30.0], [x1, 30.0], [x1, 60.0], [x0, 60.0]]) if polygon else None
    return WordAnnotation("w", box, text)


def straight_transform():  # type: ignore[no-untyped-def]
    from pero_training.prepare.transform import CurvedLineTransform

    return CurvedLineTransform(np.array([[0.0, 50.0], [200.0, 50.0]]), top=20, height=40, baseline_row=20)


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("foo foo", [("foo", 0, 25, False), ("foo", 60, 90, True)]),  # first word without polygon
        ("foo foo", [("foo", 60, 90, True)]),  # a word is missing
        ("foo foo", [(None, 0, 25, True), ("foo", 60, 90, True)]),  # a word without text
        ("foo bar", [("foo", 0, 25, True), ("baz", 60, 90, True)]),  # different spelling
        ("foo bar baz", [("foo", 0, 25, True), ("bar", 60, 90, True)]),  # text not covered
        ("foo bar", [("bar", 0, 25, True), ("foo", 60, 90, True)]),  # wrong order
    ],
)
def test_incomplete_or_inconsistent_words_give_no_alignment(
    text: str, words: list[tuple[object, ...]]
) -> None:
    from pero_training.prepare.cropper import word_alignment

    annotation = line(text=text, words=tuple(word(t, a, b, p) for t, a, b, p in words))  # type: ignore[arg-type]
    assert word_alignment(annotation, text, straight_transform()) is None


def test_repeated_words_get_their_own_occurrence() -> None:
    from pero_training.prepare.cropper import word_alignment

    annotation = line(text=" foo foo,", words=(word("foo", 0, 25), word("foo", 60, 90), word(",", 91, 95)))
    alignment = word_alignment(annotation, " foo foo,", straight_transform())  # type: ignore[arg-type]
    assert alignment is not None
    assert [(s.text_start, s.text_end) for s in alignment.spans] == [(1, 4), (5, 8), (8, 9)]
    assert alignment.spans[1].x_start == pytest.approx(60.0)
