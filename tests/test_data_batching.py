import itertools
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from pero_training.contracts import LineRecord
from pero_training.data.batching import (
    BatchLimits,
    DynamicBatchSampler,
    LineCollator,
    input_widths,
    limit_worker_threads,
    line_loader,
    pack,
)
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.sampling import TrainingSampler, evaluation_samples, select_samples
from pero_training.testing.datasets import synthetic_record, synthetic_units
from pero_training.text.normalization import NormalizationPolicy, NormalizedText


def make_dataset(path: Path, shard_bytes: int = 1 << 30) -> LineDataset:
    writer = ShardedLmdbWriter(path, "png", shard_bytes=shard_bytes)
    write_units(synthetic_units(pages=12, lines_per_page=6), writer)
    writer.close({})
    return LineDataset(path)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> LineDataset:
    return make_dataset(tmp_path_factory.mktemp("batching") / "ds")


LIMITS = BatchLimits(line_height=16, max_samples=8, max_pixels=16 * 400, max_target_length=40)


def batch_size(batch: list[int], dataset: LineDataset, limits: BatchLimits) -> tuple[int, int, int]:
    index = dataset.index
    widths = input_widths(index["width"][batch], index["height"][batch], limits.line_height)
    return len(batch), int(widths.max()), int(limits.target_lengths(index, np.array(batch)).max())


def test_input_widths_keep_aspect_ratio() -> None:
    assert input_widths(np.array([100, 10, 1, 33]), np.array([50, 48, 48, 32]), 48).tolist() == [
        96,
        10,
        1,
        50,
    ]


def test_pack_respects_limits_and_is_greedy() -> None:
    rng = np.random.default_rng(0)
    widths = np.sort(rng.integers(1, 300, 500))
    texts = rng.integers(0, 30, 500)
    limits = BatchLimits(
        line_height=10,
        max_samples=16,
        max_pixels=10 * 1200,
        max_visual_tokens=150,
        visual_stride=4,
        max_target_length=200,
    )
    batches = pack(widths, texts, limits)
    assert np.concatenate(batches).tolist() == list(range(500))
    for batch, following in itertools.pairwise(batches):
        assert limits.fits(len(batch), int(widths[batch].max()), int(texts[batch].max()))
        grown = np.append(batch, following[0])  # greedy: the next sample would not have fitted
        assert not limits.fits(len(grown), int(widths[grown].max()), int(texts[grown].max()))
    with pytest.raises(ValueError, match="does not fit the batch limits alone"):
        pack(np.array([10, 2000]), np.array([1, 1]), limits)


def test_fits_alone_selects_samples_that_can_be_batched(dataset: LineDataset) -> None:
    limits = BatchLimits(line_height=16, max_pixels=16 * 60, max_target_length=6)
    samples = np.arange(len(dataset))
    mask = limits.fits_alone(dataset.index, samples)
    widths = input_widths(dataset.index["width"], dataset.index["height"], 16)
    assert mask.tolist() == ((widths <= 60) & (dataset.index["text_length"] <= 6)).tolist()
    assert 0 < mask.sum() < len(dataset)
    with pytest.raises(ValueError):
        list(DynamicBatchSampler(dataset.index, samples, limits, shuffle=False))
    batches = list(DynamicBatchSampler(dataset.index, samples[mask], limits, shuffle=False))
    assert sorted(itertools.chain(*batches)) == samples[mask].tolist()


def test_evaluation_batches_cover_each_sample_once_across_ranks(dataset: LineDataset) -> None:
    samples = select_samples(dataset.index, dataset.sources, dataset.splits)
    seen: list[int] = []
    for rank in range(3):
        part = evaluation_samples(samples, rank, 3)
        sampler = DynamicBatchSampler(dataset.index, part, LIMITS, pool_size=16, shuffle=False, rank=rank)
        batches = list(sampler)
        assert batches == list(sampler)  # deterministic, repeatable
        for batch in batches:
            count, width, text = batch_size(batch, dataset, LIMITS)
            assert LIMITS.fits(count, width, text)
        seen.extend(itertools.chain(*batches))
    assert sorted(seen) == samples.tolist()


def test_training_batches_resume_from_any_batch(dataset: LineDataset) -> None:
    samples = np.arange(len(dataset))

    def sampler(start: int = 0) -> DynamicBatchSampler:
        stream = TrainingSampler(samples, seed=3, rank=1, world_size=2)
        return DynamicBatchSampler(dataset.index, stream, LIMITS, pool_size=20, seed=3, rank=1, start=start)

    reference = list(itertools.islice(sampler(), 30))
    assert list(itertools.islice(sampler(start=13), 17)) == reference[13:]
    assert list(itertools.islice(sampler().batches(start=29), 1)) == reference[29:]
    other_seed = DynamicBatchSampler(
        dataset.index, TrainingSampler(samples, seed=4), LIMITS, pool_size=20, seed=4
    )
    assert list(itertools.islice(other_seed, 30)) != reference


def test_collator_resizes_pads_and_places_lines() -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    image[..., 2] = 255  # red in BGR
    records = [LineRecord("a", image, "abc"), LineRecord("b", np.full((10, 5, 3), 128, np.uint8), "")]
    batch = LineCollator(line_height=10)(records)
    assert batch.images.shape == (2, 3, 10, 15)
    assert batch.context_widths().tolist() == [15, 5]
    assert batch.sample_ids == ("a", "b") and batch.texts == ("abc", "")
    assert batch.images.dtype == torch.uint8  # converted to float on the training device
    assert torch.all(batch.images[0, 2] == 255) and torch.all(batch.images[0, :2] == 0)
    assert torch.all(batch.images[1, :, :, 5:] == 0)  # right padding
    assert batch.placements[0].slices[0].scale == 0.5
    rgb = LineCollator(line_height=10, channel_order="rgb")(records)
    assert torch.all(rgb.images[0, 0] == 255)


def test_collator_uses_the_plain_crop_of_records_with_margins() -> None:
    plain = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    wide = np.zeros((30, 36, 3), dtype=np.uint8)
    wide[5:25, 3:33] = plain
    collate = LineCollator(line_height=10)
    expected = collate([LineRecord("a", plain, "abc")])
    batch = collate([LineRecord("a", wide, "abc", margins=(5, 3))])
    assert torch.equal(batch.images, expected.images)
    assert batch.placements == expected.placements


def loaded(dataset: LineDataset, workers: int, count: int = 12) -> list[tuple[tuple[str, ...], torch.Tensor]]:
    stream = TrainingSampler(np.arange(len(dataset)), seed=7)
    sampler = DynamicBatchSampler(dataset.index, stream, LIMITS, pool_size=24, seed=7)
    loader = line_loader(dataset, sampler, LineCollator(LIMITS.line_height), workers=workers)
    return [(batch.sample_ids, batch.images) for batch in itertools.islice(loader, count)]


def test_workers_and_sharding_do_not_change_batches(dataset: LineDataset, tmp_path: Path) -> None:
    reference = loaded(dataset, workers=0)
    sharded = make_dataset(tmp_path / "sharded", shard_bytes=8192)
    assert len(sharded.meta["shards"]) > 3
    for other in (loaded(dataset, workers=2), loaded(sharded, workers=0), loaded(sharded, workers=2)):
        assert [ids for ids, _ in other] == [ids for ids, _ in reference]
        assert all(torch.equal(a, b) for (_, a), (_, b) in zip(other, reference, strict=True))


def test_loader_workers_use_one_opencv_thread(dataset: LineDataset) -> None:
    sampler = DynamicBatchSampler(
        dataset.index, TrainingSampler(np.arange(len(dataset)), seed=7), LIMITS, seed=7
    )
    loader = line_loader(dataset, sampler, LineCollator(LIMITS.line_height), workers=2)
    assert loader.worker_init_fn is limit_worker_threads
    assert line_loader(dataset, sampler, LineCollator(LIMITS.line_height)).worker_init_fn is None
    before = cv2.getNumThreads()
    try:
        limit_worker_threads(0)
        assert cv2.getNumThreads() == 1
    finally:
        cv2.setNumThreads(before)


def test_target_budget_counts_normalized_characters_and_special_tokens(tmp_path: Path) -> None:
    texts = ["\u0344", "a\u0344b", "e\u0301", "abc"]  # NFC expands U+0344 to two code points
    writer = ShardedLmdbWriter(tmp_path / "ds", "png")
    writer.write_unit("u", [synthetic_record(f"l{i}", text=t) for i, t in enumerate(texts)], {})
    writer.close({})
    index = LineDataset(tmp_path / "ds").index
    nfc = [len(NormalizedText.from_raw(t, NormalizationPolicy.NFC).text) for t in texts]
    assert nfc == [2, 3, 1, 3]  # "a" + U+0308 composes to "ä"; U+0301 stays
    assert index["nfc_length"].tolist() == nfc and index["text_length"].tolist() == [1, 3, 2, 3]
    samples = np.arange(4)
    assert BatchLimits(max_target_length=1).fits_alone(index, samples).tolist() == [False, False, True, False]
    identity = BatchLimits(max_target_length=1, normalization="identity")
    assert identity.fits_alone(index, samples).tolist() == [True, False, False, False]
    with_eos = BatchLimits(max_target_length=3, target_overhead=1)
    assert with_eos.target_lengths(index).tolist() == [3, 4, 2, 4]
    assert with_eos.fits_alone(index, samples).tolist() == [True, False, True, False]
    # Padded budget: 2 samples x max target length (with overhead).
    batches = list(
        DynamicBatchSampler(
            index, samples, BatchLimits(max_target_length=8, target_overhead=1), shuffle=False
        )
    )
    for batch in batches:
        assert len(batch) * max(with_eos.target_lengths(index, np.array(batch))) <= 8


def test_collator_placement_matches_rounded_resize_width() -> None:
    record = LineRecord("a", np.full((32, 33, 3), 200, np.uint8), "abc")  # 33 * 48 / 32 = 49.5 → 50
    batch = LineCollator(line_height=48)([record, LineRecord("b", np.zeros((48, 80, 3), np.uint8), "x")])
    line = batch.placements[0].slices[0]
    assert batch.images.shape[3] == 80 and batch.context_widths().tolist() == [50, 80]
    assert line.input_end == pytest.approx(50.0)
    assert line.crop_to_input(33) == pytest.approx(50.0) and line.crop_to_input(16.5) == pytest.approx(25.0)
    assert line.input_to_crop(50) == pytest.approx(33.0)
    content = batch.content_mask()[0]
    assert content[:50].all() and not content[50:].any()  # the last resized column is content
    assert torch.all(batch.images[0, :, :, :50] > 0.7) and torch.all(batch.images[0, :, :, 50:] == 0.0)
