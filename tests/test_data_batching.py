import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from pero_training.contracts import LineRecord
from pero_training.data.batching import (
    BatchLimits,
    DynamicBatchSampler,
    LineCollator,
    input_widths,
    line_loader,
    pack,
)
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.sampling import TrainingSampler, evaluation_samples, select_samples
from pero_training.testing.datasets import synthetic_units


def make_dataset(path: Path, shard_bytes: int = 1 << 30) -> LineDataset:
    writer = ShardedLmdbWriter(path, "png", shard_bytes=shard_bytes)
    write_units(synthetic_units(pages=12, lines_per_page=6), writer)
    writer.close({})
    return LineDataset(path)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> LineDataset:
    return make_dataset(tmp_path_factory.mktemp("batching") / "ds")


LIMITS = BatchLimits(line_height=16, max_samples=8, max_pixels=16 * 400, max_text_length=40)


def batch_size(batch: list[int], dataset: LineDataset, limits: BatchLimits) -> tuple[int, int, int]:
    index = dataset.index
    widths = input_widths(index["width"][batch], index["height"][batch], limits.line_height)
    return len(batch), int(widths.max()), int(index["text_length"][batch].max())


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
        max_text_length=200,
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
    limits = BatchLimits(line_height=16, max_pixels=16 * 60, max_text_length=6)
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
    assert torch.all(batch.images[0, 2] == 1.0) and torch.all(batch.images[0, :2] == 0.0)
    assert torch.all(batch.images[1, :, :, 5:] == 0.0)  # right padding
    assert batch.placements[0].slices[0].scale == 0.5
    rgb = LineCollator(line_height=10, channel_order="rgb")(records)
    assert torch.all(rgb.images[0, 0] == 1.0)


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
