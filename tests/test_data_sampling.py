import itertools
from pathlib import Path

import numpy as np
import pytest

from pero_training.data.index import IndexFlags, LineIndex
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.sampling import (
    TrainingSampler,
    block_permutation,
    evaluation_samples,
    select_samples,
    source_weights,
)
from pero_training.testing.datasets import synthetic_index, synthetic_units


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> LineDataset:
    path = tmp_path_factory.mktemp("sampling") / "ds"
    writer = ShardedLmdbWriter(path, "png")
    write_units(synthetic_units(pages=8), writer)
    writer.close({})
    return LineDataset(path)


def take(sampler: TrainingSampler, count: int) -> list[int]:
    return list(itertools.islice(sampler, count))


def test_selection_by_split_source_and_flags(dataset: LineDataset) -> None:
    def select(**kwargs: object) -> list[int]:
        return select_samples(dataset.index, dataset.sources, dataset.splits, **kwargs).tolist()  # type: ignore[arg-type]

    assert select() == list(range(40))
    val = select(splits=["val"])
    assert val == list(range(10, 15)) + list(range(25, 30))
    assert select(sources=["b"], splits=["val"]) == list(range(25, 30))
    aligned = select(require=IndexFlags.ALIGNED_SPANS)
    assert aligned == [i for i in range(40) if i % 5 in (0, 2, 4)]
    assert select(splits=["missing"]) == []
    assert select(mask=dataset.index["width"] > 50) == np.flatnonzero(dataset.index["width"] > 50).tolist()


def test_ranks_draw_disjoint_samples_covering_each_pass() -> None:
    samples = np.arange(100, 203)
    for world_size in (1, 2, 3, 4):
        passes = [
            take(TrainingSampler(samples, seed=5, rank=r, world_size=world_size), 103 // world_size)
            for r in range(world_size)
        ]
        drawn = [s for part in passes for s in part]
        assert len(drawn) == len(set(drawn))  # disjoint between ranks within a pass
        assert set(drawn) <= set(samples.tolist())
    # Two full passes of one rank: each pass is a permutation; passes differ.
    stream = take(TrainingSampler(samples, seed=5), 206)
    assert sorted(stream[:103]) == sorted(stream[103:]) == samples.tolist()
    assert stream[:103] != stream[103:]


def test_sampling_is_deterministic_per_seed() -> None:
    samples = np.arange(50)
    assert take(TrainingSampler(samples, seed=1), 120) == take(TrainingSampler(samples, seed=1), 120)
    assert take(TrainingSampler(samples, seed=1), 50) != take(TrainingSampler(samples, seed=2), 50)
    with_replacement = take(TrainingSampler(samples, seed=1, replacement=True), 200)
    assert with_replacement == take(TrainingSampler(samples, seed=1, replacement=True), 200)
    assert len(set(with_replacement)) < 50 or len(with_replacement) != len(set(with_replacement))


def test_weighted_source_mixture(dataset: LineDataset) -> None:
    samples = select_samples(dataset.index, dataset.sources, dataset.splits)
    groups, weights = source_weights(dataset.index, dataset.sources, samples, {"a": 3.0, "b": 1.0})
    sampler = TrainingSampler(samples, seed=0, groups=groups, weights=weights)
    drawn = np.array(take(sampler, 4000))
    share_a = np.mean(dataset.index["source"][drawn] == dataset.sources.index("a"))
    assert 0.72 < share_a < 0.78
    only_a = TrainingSampler(
        samples, groups=groups, weights={dataset.sources.index("a"): 1.0, dataset.sources.index("b"): 0.0}
    )
    assert set(dataset.index["source"][take(only_a, 100)]) == {dataset.sources.index("a")}
    with pytest.raises(ValueError, match="no sampling weight for sources"):
        source_weights(dataset.index, dataset.sources, samples, {"a": 1.0})
    with pytest.raises(ValueError, match="without selected samples"):
        source_weights(dataset.index, dataset.sources, samples, {"a": 1.0, "b": 1.0, "c": 1.0})


def test_too_few_samples_for_ranks_are_rejected() -> None:
    with pytest.raises(ValueError, match="too few samples"):
        TrainingSampler(np.arange(2), world_size=3)
    assert len(take(TrainingSampler(np.arange(2), world_size=3, rank=2, replacement=True), 5)) == 5


def test_block_permutation_keeps_blocks_together() -> None:
    samples = np.arange(1000, 1100)
    order = block_permutation(samples, np.random.default_rng(0), 10)
    assert sorted(order.tolist()) == samples.tolist()
    blocks = [set(order[i : i + 10] // 10) for i in range(0, 100, 10)]
    assert all(len(block) == 1 for block in blocks)
    assert order.tolist() != samples.tolist()


@pytest.mark.parametrize("length", [0, 1, 7, 100])
def test_evaluation_partition_covers_every_sample_once(length: int) -> None:
    samples = np.arange(length) * 3
    for world_size in (1, 2, 3, 8):
        parts = [evaluation_samples(samples, r, world_size) for r in range(world_size)]
        assert np.concatenate(parts).tolist() == samples.tolist()
        sizes = [len(p) for p in parts]
        assert max(sizes) - min(sizes) <= 1


def test_sampler_memory_on_a_large_index(tmp_path: Path) -> None:
    """Selection and sampling on a million-sample index stay within a few arrays of 8 bytes per sample."""
    import tracemalloc

    synthetic_index(tmp_path / "index", 1_000_000)
    index = LineIndex(tmp_path / "index", 1_000_000)
    tracemalloc.start()
    samples = select_samples(index, ["s0", "s1", "s2"], [None], require=IndexFlags(0))
    groups, weights = source_weights(index, ["s0", "s1", "s2"], samples, {"s0": 1, "s1": 1, "s2": 2})
    drawn = take(TrainingSampler(samples, groups=groups, weights=weights), 10_000)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(set(drawn)) == 10_000
    assert peak < 64 * 1_000_000  # bytes; a few int64 arrays, no per-sample Python objects
