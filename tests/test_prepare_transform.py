from pathlib import Path

import cv2
import numpy as np
import pytest

from pero_training.prepare.page_xml import parse_page_xml
from pero_training.prepare.transform import CurvedLineTransform, TransformError
from pero_training.testing.pages import write_page


def test_straight_line_samples_the_expected_pixels() -> None:
    # Page whose value encodes its x coordinate (and y in the second channel).
    xs, ys = np.meshgrid(np.arange(200), np.arange(100))
    page = np.stack([xs, ys, np.zeros_like(xs)], axis=2).astype(np.uint8)
    transform = CurvedLineTransform(
        np.array([[20.0, 60.0], [120.0, 60.0]]), top=30, height=40, baseline_row=30
    )
    assert transform.width == 101 and transform.scale == 1.0
    crop = transform.crop(page)
    assert crop.shape == (40, 101, 3)
    assert crop[30, :, 0].tolist() == list(range(20, 121))
    assert crop[:, 50, 1].tolist() == list(range(30, 70))


def test_scale_and_normal_direction() -> None:
    transform = CurvedLineTransform(
        np.array([[0.0, 50.0], [100.0, 50.0]]), top=20, height=48, baseline_row=36
    )
    assert transform.scale == pytest.approx(1.8)
    above = transform.crop_to_page(np.array([[0.0, 0.0]]))[0]
    below = transform.crop_to_page(np.array([[0.0, 47.0]]))[0]
    assert above[1] == pytest.approx(30.0) and below[1] > 50.0


@pytest.mark.parametrize("radius", [None, 300.0, 1000.0])
def test_curved_lines_are_rectified(tmp_path: Path, radius: float | None) -> None:
    truth = write_page(tmp_path, "p", ["Brno river 1848 town", "request account name"], radius=radius)
    page = parse_page_xml(tmp_path / "p.xml")
    image = cv2.imread(str(tmp_path / "p.png"))
    for line, expected in zip(page.lines, truth, strict=True):
        assert line.baseline is not None
        transform = CurvedLineTransform(
            line.baseline, top=expected.baseline_row, height=40, baseline_row=expected.baseline_row
        )
        crop = transform.crop(image).astype(float)
        reference = expected.record.image.astype(float)
        width = min(crop.shape[1], reference.shape[1])
        assert abs(crop.shape[1] - reference.shape[1]) <= 1
        assert np.abs(crop[:, :width] - reference[:, :width]).mean() < (1 if radius is None else 15)
        points = np.array([[5.0, 4.0], [120.0, 30.0], [200.0, 38.0]])
        assert np.abs(transform.page_to_crop(expected.line_to_page(points)) - points).max() < 0.25


def test_point_roundtrip_on_curved_baseline() -> None:
    baseline = np.array([[0.0, 100.0], [100.0, 80.0], [200.0, 90.0], [300.0, 130.0]])
    transform = CurvedLineTransform(baseline, top=25, height=48, baseline_row=34)
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(1, transform.width - 2, 200), rng.uniform(0, 47, 200)])
    assert np.abs(transform.page_to_crop(transform.crop_to_page(points)) - points).max() < 0.05


@pytest.mark.parametrize("smoothing_sigma", [0.0, 0.5])
def test_margins_surround_an_unchanged_plain_crop(smoothing_sigma: float) -> None:
    rng = np.random.default_rng(1)
    page = rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)
    baseline = np.array([[60.0, 150.0], [150.0, 135.0], [250.0, 140.0], [330.0, 165.0]])
    kwargs = {"top": 25, "height": 48, "baseline_row": 34.5, "smoothing_sigma": smoothing_sigma}
    plain = CurvedLineTransform(baseline, **kwargs)  # type: ignore[arg-type]
    wide = CurvedLineTransform(baseline, margin_rows=12, margin_columns=6, **kwargs)  # type: ignore[arg-type]
    assert (wide.height, wide.width) == (plain.height, plain.width)
    assert (wide.crop_height, wide.crop_width) == (48 + 24, plain.width + 12)
    for a, b in zip(plain.maps(), wide.maps(), strict=True):
        assert np.array_equal(a, b[12:-12, 6:-6])
    crop, wide_crop = plain.crop(page), wide.crop(page)
    assert wide_crop.shape == (72, plain.width + 12, 3)
    # Identical sampling positions; remap's fixed-point coordinates may differ in rare rounding cases.
    difference = np.abs(wide_crop[12:-12, 6:-6].astype(int) - crop.astype(int))
    assert difference.max() <= 1 and (difference > 0).mean() < 0.01
    # Margin columns continue the end tangents at one column step; margin rows the end normals.
    step = plain.length / (plain.width - 1)
    first = wide.crop_to_page(np.array([[-6.0, plain.baseline_row]]))[0]
    tangent = (plain.center[1] - plain.center[0]) / np.linalg.norm(plain.center[1] - plain.center[0])
    assert first == pytest.approx(plain.center[0] - 6 * step * tangent, abs=0.05)


def test_point_roundtrip_includes_margins() -> None:
    baseline = np.array([[50.0, 100.0], [150.0, 80.0], [250.0, 90.0], [350.0, 130.0]])
    plain = CurvedLineTransform(baseline, top=25, height=48, baseline_row=34)
    wide = CurvedLineTransform(baseline, top=25, height=48, baseline_row=34, margin_rows=12, margin_columns=6)
    rng = np.random.default_rng(0)
    inside = np.column_stack([rng.uniform(1, plain.width - 2, 100), rng.uniform(0, 47, 100)])
    # Crop coordinates refer to the plain crop with or without margins.
    assert np.abs(wide.crop_to_page(inside) - plain.crop_to_page(inside)).max() < 1e-9
    assert np.abs(wide.page_to_crop(plain.crop_to_page(inside)) - inside).max() < 0.05
    margin = np.array([[-5.0, -10.0], [-3.0, 55.0], [plain.width + 4.0, -8.0], [plain.width + 2.0, 58.0]])
    assert np.abs(wide.page_to_crop(wide.crop_to_page(margin)) - margin).max() < 0.05


def test_params_roundtrip() -> None:
    baseline = np.array([[10.0, 100.0], [150.0, 80.5], [300.25, 95.0]])
    transform = CurvedLineTransform(
        baseline, top=25, height=48, baseline_row=34, smoothing_sigma=0.5, margin_rows=5, margin_columns=3
    )
    rebuilt = CurvedLineTransform.from_params(transform.to_params())
    assert (rebuilt.width, rebuilt.crop_width, rebuilt.crop_height) == (
        transform.width,
        transform.crop_width,
        transform.crop_height,
    )
    params = transform.to_params()
    del params["margin_rows"], params["margin_columns"]  # parameters written before margins existed
    assert CurvedLineTransform.from_params(params).crop_height == 48
    for original, copy in zip(transform.maps(), rebuilt.maps(), strict=True):
        assert np.allclose(original, copy, atol=1e-3)
    with pytest.raises(TransformError):
        CurvedLineTransform.from_params({**transform.to_params(), "version": 99})


@pytest.mark.parametrize(
    ("baseline", "kwargs"),
    [
        (np.array([[1.0, 1.0]]), {}),
        (np.array([[1.0, 1.0], [1.0, 1.0]]), {}),
        (np.array([[0.0, 0.0], [10.0, 0.0]]), {"top": 0}),
        (np.array([[0.0, 0.0], [10.0, 0.0]]), {"baseline_row": 47.5}),
    ],
)
def test_invalid_geometry(baseline: np.ndarray, kwargs: dict[str, float]) -> None:
    arguments: dict[str, float] = {"top": 10, "height": 48, "baseline_row": 30, **kwargs}
    with pytest.raises(TransformError):
        CurvedLineTransform(baseline, **arguments)  # type: ignore[arg-type]


def test_line_outside_page() -> None:
    transform = CurvedLineTransform(
        np.array([[500.0, 500.0], [600.0, 500.0]]), top=10, height=20, baseline_row=10
    )
    with pytest.raises(TransformError, match="outside"):
        transform.crop(np.zeros((100, 100, 3), dtype=np.uint8))


def test_margins_do_not_make_an_outside_line_valid() -> None:
    # The plain crop ends at y = -2.18, above the page; only its margin rows would reach the image.
    baseline = np.array([[10.0, -6.0], [90.0, -6.0]])
    page = np.zeros((100, 100, 3), dtype=np.uint8)
    for margin_rows in (0, 12):
        transform = CurvedLineTransform(baseline, top=10, height=48, baseline_row=34, margin_rows=margin_rows)
        assert transform.maps()[1].max() > 0 if margin_rows else transform.maps()[1].max() < 0
        with pytest.raises(TransformError, match="outside"):
            transform.crop(page)
