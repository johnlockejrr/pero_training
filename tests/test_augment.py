import itertools
import json
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from pero_training.augment import (
    GeometryAugmenter,
    LineGeometry,
    PixelAugmenter,
    RecordAugmenter,
    apply_geometry,
    model_input,
)
from pero_training.augment.fields import hierarchical_noise, log_uniform, mean_reverting_walk
from pero_training.augment.geometry import source_positions
from pero_training.cli import main
from pero_training.config import (
    AUGMENTATION_PRESETS,
    ConfigError,
    GeometryAugmentation,
    PixelAugmentation,
    PixelOperation,
    config_from_dict,
    load_config,
)
from pero_training.contracts import AlignedSpan, Alignment, AlignmentSource, AlignmentStatus, LineRecord
from pero_training.data.batching import BatchLimits, LineCollator, batch_seed, input_widths, line_loader
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.testing.datasets import synthetic_units

STRONG = GeometryAugmentation(
    probability=1.0,
    vertical_scale=1.15,
    horizontal_scale=1.2,
    shift=0.05,
    wander=0.03,
    stretch=0.1,
    max_stretch=1.5,
    slant=0.15,
)


def coded_record(width: int = 120, height: int = 40, margins: tuple[int, int] = (10, 5)) -> LineRecord:
    """A record whose image encodes the plain-crop x in channel 0 (x * 2) and y in channel 1 (y * 4 + 40),
    margins included, with one aligned span per 20 columns."""
    rows, columns = margins
    ys, xs = np.mgrid[-rows : height + rows, -columns : width + columns]
    image = np.stack([2 * xs + 20, 4 * ys + 60, np.zeros_like(xs)], axis=2).clip(0, 255).astype(np.uint8)
    spans = tuple(AlignedSpan(i, i + 1, 20.0 * i, 20.0 * (i + 1)) for i in range(width // 20))
    alignment = Alignment(AlignmentSource.SYNTHETIC, AlignmentStatus.ALIGNED, spans)
    return LineRecord("doc-p/l", image, "x" * len(spans), alignment=alignment, margins=margins)


def identity(width: int, height: int) -> LineGeometry:
    return LineGeometry(np.arange(width, dtype=np.float64), np.zeros(width), 1.0, 0.0)


# Fields -----------------------------------------------------------------------------------------------


def test_fields_have_the_requested_statistics() -> None:
    rng = np.random.default_rng(0)
    walk = mean_reverting_walk(20000, rng, rms=2.0, correlation_length=100, limit=100)
    assert abs(walk.mean()) < 0.05 and 1.0 < walk.std() < 3.0
    assert np.abs(np.diff(walk)).mean() < 0.5  # slowly varying
    noise = hierarchical_noise(5000, rng, rms=0.1, base_period=128, limit=10)
    assert noise.std() == pytest.approx(0.1, rel=1e-3)  # the soft limit lowers it slightly
    assert np.abs(mean_reverting_walk(1000, rng, rms=5, correlation_length=50, limit=1.0)).max() < 1.0
    assert not mean_reverting_walk(10, rng, rms=0, correlation_length=5, limit=1).any()
    factors = [log_uniform(rng, 1.2) for _ in range(1000)]
    assert 1 / 1.2 <= min(factors) < 0.9 and 1.1 < max(factors) <= 1.2
    assert log_uniform(rng, 1.0) == 1.0


def test_source_positions_keep_the_crop_ends() -> None:
    positions = source_positions(np.exp(np.random.default_rng(1).normal(0, 0.3, 150)), 100)
    assert positions[0] == 0 and positions[-1] == pytest.approx(99)
    assert np.all(np.diff(positions) > 0)


# Geometry ---------------------------------------------------------------------------------------------


def test_identity_geometry_returns_the_plain_crop() -> None:
    record = coded_record()
    augmented = apply_geometry(record, identity(120, 40))
    assert augmented.margins == (0, 0) and augmented.geometry is None
    assert np.array_equal(augmented.image, record.plain_image())
    assert augmented.alignment == record.alignment and augmented.text == record.text


def test_shift_scale_and_slant_sample_the_margins() -> None:
    record = coded_record()
    b = (40 - 1) / 2  # no crop transform: the middle row is the baseline
    shifted = apply_geometry(record, LineGeometry(np.arange(120.0), np.full(120, 3.0), 1.0, 0.0))
    # Moving the line down by 3 rows shows 3 rows of the top margin: output row v shows plain row v - 3.
    assert shifted.image[0, 50, 1] == 4 * (0 - 3) + 60
    zoomed_out = apply_geometry(record, LineGeometry(np.arange(120.0), np.zeros(120), 0.8, 0.0))
    assert zoomed_out.image[0, 50, 1] == pytest.approx(4 * (b + (0 - b) / 0.8) + 60, abs=1)
    slanted = apply_geometry(record, LineGeometry(np.arange(120.0), np.zeros(120), 1.0, 0.2))
    assert slanted.image[0, 0, 0] == pytest.approx(2 * (0.2 * b) + 20, abs=1)  # top row leans right
    assert slanted.image[39, 0, 0] == 20 - 2 * 4  # bottom row reads the left margin (x = -3.9, clamped)


def test_alignment_follows_the_pixels() -> None:
    record = coded_record(margins=(10, 5))
    rng = np.random.default_rng(3)
    augmenter = GeometryAugmenter(STRONG.model_copy(update={"slant": 0.0}))
    for _ in range(20):
        geometry = augmenter.sample(120, 40, rng)
        augmented = apply_geometry(record, geometry)
        assert augmented.width == geometry.width
        assert augmented.alignment is not None and record.alignment is not None
        row = round((40 - 1) / 2)  # the baseline row: no slant, vertical changes keep columns
        for before, after in zip(record.alignment.spans, augmented.alignment.spans, strict=True):
            centre = (after.x_start + after.x_end) / 2
            seen_x = (float(augmented.image[row, min(int(centre), geometry.width - 1), 0]) - 20) / 2
            assert seen_x == pytest.approx((before.x_start + before.x_end) / 2, abs=2.5)
        spans = augmented.alignment.spans
        assert spans[0].x_start == 0 and spans[-1].x_end == pytest.approx(geometry.width)
        assert all(a.x_end <= b.x_start + 1e-9 for a, b in itertools.pairwise(spans))


def test_augmenter_is_seeded_and_respects_probability() -> None:
    record = coded_record()
    augmenter = GeometryAugmenter(STRONG)
    first = augmenter(record, np.random.default_rng(5))
    assert np.array_equal(first.image, augmenter(record, np.random.default_rng(5)).image)
    assert not np.array_equal(first.image, augmenter(record, np.random.default_rng(6)).image)
    assert GeometryAugmenter(GeometryAugmentation())(record, np.random.default_rng(0)) is record
    widths = [augmenter(record, np.random.default_rng(s)).width for s in range(50)]
    assert min(widths) >= round(119 / 1.2) + 1 and max(widths) <= round(119 * 1.2) + 1
    assert len(set(widths)) > 10


def test_records_without_margins_are_augmented() -> None:
    record = coded_record(margins=(0, 0))
    augmented = GeometryAugmenter(STRONG)(record, np.random.default_rng(1))
    assert augmented.height == 40 and augmented.margins == (0, 0)


# Pixel ------------------------------------------------------------------------------------------------

ALL_PIXEL = PixelAugmentation(**{name: {"probability": 1.0} for name in PixelAugmentation.model_fields})


def test_pixel_augmentation_keeps_shapes_range_and_padding() -> None:
    images = torch.rand(4, 3, 24, 100, generator=torch.Generator().manual_seed(0)) * 0.6 + 0.2
    widths = torch.tensor([100, 70, 40, 5])
    out = PixelAugmenter(ALL_PIXEL)(images.clone(), widths, seed=1)
    assert out.shape == images.shape and out.dtype == images.dtype
    assert out.min() >= 0 and out.max() <= 1
    assert torch.all(out[1, :, :, 70:] == 0) and torch.all(out[3, :, :, 5:] == 0)
    assert not torch.allclose(out[0], images[0])


def test_pixel_augmentation_is_seeded_and_ignores_padding() -> None:
    images = torch.rand(1, 3, 24, 60, generator=torch.Generator().manual_seed(0))
    augmenter = PixelAugmenter(ALL_PIXEL)
    widths = torch.tensor([60])
    first = augmenter(images.clone(), widths, seed=7)
    assert torch.equal(first, augmenter(images.clone(), widths, seed=7))
    assert not torch.equal(first, augmenter(images.clone(), widths, seed=8))
    # The same line in a wider padded batch: padding content does not leak into the filtered line. (Noise
    # draws depend on the batch shape; low resolution resamples the whole padded width.)
    off = PixelOperation(range=(0, 1))
    filters = PixelAugmenter(ALL_PIXEL.model_copy(update={"noise": off, "low_resolution": off}))
    padded = torch.cat([images, torch.zeros(1, 3, 24, 40)], dim=3)
    alone, wide = filters(images.clone(), widths, seed=7), filters(padded, widths, seed=7)
    assert torch.allclose(wide[..., :60], alone, atol=1e-5)


def test_model_input_converts_uint8_on_the_device() -> None:
    record = LineRecord("l", np.full((16, 30, 3), 51, dtype=np.uint8), "abc")
    batch = LineCollator(line_height=16)([record])
    assert batch.images.dtype == torch.uint8
    converted = model_input(batch, "cpu")
    assert converted.images.dtype == torch.float32 and torch.allclose(converted.images, torch.tensor(0.2))
    augmented = model_input(batch, "cpu", PixelAugmenter(ALL_PIXEL))
    assert not torch.allclose(augmented.images, converted.images)


# Collation, config, preview ---------------------------------------------------------------------------


def test_collator_augments_reproducibly_per_batch() -> None:
    records = [coded_record(), LineRecord("other", np.zeros((40, 50, 3), np.uint8), "y")]
    collate = LineCollator(line_height=20, augment=GeometryAugmenter(STRONG), seed=11)
    first, second = collate(records), collate(records)
    assert torch.equal(first.images, second.images)
    assert not torch.equal(
        first.images, LineCollator(20, augment=GeometryAugmenter(STRONG), seed=12)(records).images
    )
    assert first.placements[0].slices[0].line_width != 120 or first.images.shape[3] != 60
    assert batch_seed(1, ("a", "b")) != batch_seed(1, ("a", "c")) != batch_seed(1, ("a", "c"), stream=1)


def test_record_augmenter_compresses_after_geometry() -> None:
    record = coded_record()
    config = load_config(
        None, ["augmentation.pixel.jpeg.probability=1", "augmentation.pixel.jpeg.range=[10, 10]"]
    )
    compressed = RecordAugmenter(config.augmentation)(record, np.random.default_rng(0))
    assert compressed.margins == record.margins and compressed.alignment == record.alignment
    assert compressed.image.shape == record.image.shape and not np.array_equal(compressed.image, record.image)
    both = load_config(None, ["augmentation.preset=handwriting", "augmentation.pixel.jpeg.probability=1"])
    augmented = RecordAugmenter(both.augmentation)(record, np.random.default_rng(0))
    assert augmented.margins == (0, 0)  # geometry first, then JPEG
    assert RecordAugmenter(load_config().augmentation)(record, np.random.default_rng(0)) is record


def test_width_factor_reserves_room_for_widened_lines() -> None:
    limits = BatchLimits(line_height=10, width_factor=1.15)
    assert limits.packing_widths(np.array([100]), np.array([10])).tolist() == [116]  # + 1 for rounding
    # The widest augmentation of every crop size fits its reserved width.
    for factor in (1.08, 1.15, 1.3):
        limits = BatchLimits(line_height=48, width_factor=factor)
        widths, heights = np.meshgrid(np.arange(2, 400), np.array([30, 40, 48, 64, 100]))
        widths, heights = widths.ravel(), heights.ravel()
        augmented = np.round((widths - 1) * factor).astype(np.int64) + 1
        assert np.all(input_widths(augmented, heights, 48) <= limits.packing_widths(widths, heights))
    with pytest.raises(ValueError):
        BatchLimits(width_factor=0.9)
    assert STRONG.width_factor == 1.2 and GeometryAugmentation(horizontal_scale=1.3).width_factor == 1.0


def test_a_recurring_batch_gets_new_draws_at_each_position(tmp_path: Path) -> None:
    writer = ShardedLmdbWriter(tmp_path / "ds", "png")
    write_units(synthetic_units(), writer)
    writer.close({})
    dataset = LineDataset(tmp_path / "ds")
    config = load_config(None, ["augmentation.preset=handwriting"]).augmentation
    collate = LineCollator(16, augment=RecordAugmenter(config), seed=3)
    pixel = PixelAugmenter(config.pixel)

    def run(workers: int) -> list[torch.Tensor]:
        batches = line_loader(dataset, [[4], [4], [4, 5]], collate, workers=workers)
        return [model_input(b, "cpu", pixel).images for b in batches]

    first = run(0)
    assert not torch.equal(first[0], first[1])  # the same one-line batch at two positions
    assert all(torch.equal(a, b) for a, b in zip(first, run(0), strict=True))  # reproducible
    assert all(torch.equal(a, b) for a, b in zip(first, run(2), strict=True))  # independent of workers


def test_presets_fill_values_and_explicit_values_win() -> None:
    config = load_config(None, ["augmentation.preset=handwriting", "augmentation.geometry.slant=0.05"])
    geometry = config.augmentation.geometry
    assert geometry.slant == 0.05
    assert geometry.probability == AUGMENTATION_PRESETS["handwriting"]["geometry"]["probability"]
    assert config.augmentation.pixel.blur.probability > 0 and config.augmentation.pixel.blur.range == (
        0.3,
        1.0,
    )
    assert config_from_dict(config.model_dump(mode="json")) == config  # the resolved form is stable
    partial = load_config(None, ["augmentation.pixel.jpeg.probability=0.5"]).augmentation.pixel.jpeg
    assert partial.probability == 0.5 and partial.range == (40, 90)
    assert load_config().augmentation.geometry.probability == 0  # off by default
    with pytest.raises(ValueError, match="range"):
        load_config(None, ["augmentation.pixel.blur.range=[2, 1]"])
    with pytest.raises(ConfigError, match="preset"):
        load_config(None, ["augmentation.preset=[a]"])


@pytest.mark.parametrize(
    "override",
    [
        "gamma.range=[-1, 2]",
        "noise.range=[-0.1, 0.1]",
        "low_resolution.range=[0, 0.5]",
        "jpeg.range=[500, 600]",
    ],
)
def test_operation_ranges_are_bounded(override: str) -> None:
    with pytest.raises(ConfigError, match="must lie within"):
        load_config(None, [f"augmentation.pixel.{override}"])


def test_presets_work_on_top_of_base_yaml() -> None:
    base = Path(__file__).parents[1] / "configs" / "base.yaml"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load_config(base) == load_config()
        config = load_config(base, ["augmentation.preset=handwriting"])
        assert config.augmentation.geometry.probability > 0 and config.augmentation.pixel.blur.probability > 0
        config_from_dict(config.model_dump(mode="json"))  # its resolved form loads without a warning
    switched = config.model_dump(mode="json")
    switched["augmentation"]["preset"] = "printed"
    with pytest.warns(UserWarning, match="no effect"):
        config_from_dict(switched)


def test_cli_augment_preview(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    writer = ShardedLmdbWriter(tmp_path / "ds", "png")
    write_units(synthetic_units(), writer)
    writer.close({})
    output = tmp_path / "preview.png"
    arguments = ["data", "augment-preview", str(tmp_path / "ds"), "--output", str(output), "--lines", "3"]
    overrides = ["-o", "augmentation.preset=handwriting", "-o", "preprocessing.line_height=16"]
    assert main([*arguments, "--variants", "2", "--device", "cpu", *overrides]) == 0
    result = json.loads(capsys.readouterr().out)
    image = cv2.imread(str(output))
    assert result["lines"] == 3 and image is not None and image.shape[0] == 3 * (3 * (16 + 2) + 8)
