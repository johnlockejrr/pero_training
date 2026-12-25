"""Virtual dataset mixtures: qualified IDs, selection, weighted rank-aware sampling, resume, coverage."""

from __future__ import annotations

import itertools
import pickle
from pathlib import Path

import numpy as np
import pytest

from pero_training.config import load_config
from pero_training.data.batching import DynamicBatchSampler, LineCollator, line_loader
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.mixture import DatasetMixture
from pero_training.data.sampling import evaluation_samples
from pero_training.testing.datasets import synthetic_units
from pero_training.training.data import select_run_data, training_limits, training_sampler


def _dataset(path: Path, pages: int, sources: tuple[str, ...]) -> LineDataset:
    writer = ShardedLmdbWriter(path, "png")
    write_units(synthetic_units(pages=pages, sources=sources), writer)
    writer.close({})
    return LineDataset(path)


@pytest.fixture
def two(tmp_path: Path) -> DatasetMixture:
    # Both datasets use the same line IDs: qualification must keep them apart.
    return DatasetMixture(
        {
            "first": _dataset(tmp_path / "first", 6, ("a", "b")),
            "second": _dataset(tmp_path / "second", 12, ("a",)),
        }
    )


def _config(tmp_path: Path, *overrides: str):  # type: ignore[no-untyped-def]
    datasets = (
        f"data.datasets=[{{name: first, path: {tmp_path / 'first'}, weight: 3, validation_splits: [val]}},"
        f" {{name: second, path: {tmp_path / 'second'}, weight: 1, validation_splits: [val]}}]"
    )
    return load_config(None, [datasets, "data.max_samples=4", *overrides])


def test_mixture_qualifies_ids_and_sources(two: DatasetMixture) -> None:
    first, second = two.datasets
    assert len(two) == len(first) + len(second) == 90
    assert two.sources == ["first/a", "first/b", "second/a"]
    record = two[0]
    assert record.line_id == "first/" + first[0].line_id and record.source == "first/a"
    record = two[len(first)]
    assert record.line_id == "second/" + second[0].line_id and record.source == "second/a"
    assert two.metadata(len(first))["line_id"] == record.line_id
    ids = [two.metadata(i)["line_id"] for i in range(len(two))]
    assert len(set(ids)) == len(ids)  # unique although the member datasets share line IDs
    # Index columns: concatenated, sources/splits mapped to the mixture's tables, plus `dataset`.
    assert np.array_equal(two.index["width"], np.concatenate([first.index["width"], second.index["width"]]))
    assert two.index["dataset"].tolist() == [0] * len(first) + [1] * len(second)
    for sample in (0, 7, len(first), len(two) - 1):
        record = two[sample]
        assert two.sources[two.index["source"][sample]] == record.source
        assert two.splits[two.index["split"][sample]] == record.split
    with pytest.raises(IndexError):
        two.locate(len(two))
    # Pickling (for loader workers) drops the cached columns.
    clone = pickle.loads(pickle.dumps(two))
    assert clone[5].line_id == two[5].line_id and not clone.index._columns


def test_mixture_selection_and_fingerprint(two: DatasetMixture, tmp_path: Path) -> None:
    selected = two.select({"first": ["val"], "second": ["train"]})
    datasets = two.index["dataset"][selected]
    splits = [two.splits[s] for s in two.index["split"][selected]]
    assert set(zip(datasets.tolist(), splits, strict=True)) == {(0, "val"), (1, "train")}
    assert len(two.select({"first": []})) == 0
    with pytest.raises(ValueError, match="no split"):
        two.select({"first": ["test"]})
    with pytest.raises(ValueError, match="unknown dataset"):
        two.select({"third": ["train"]})
    # The fingerprint follows content, names and order, not paths.
    moved = tmp_path / "moved"
    (tmp_path / "second").rename(moved)
    same = DatasetMixture({"first": LineDataset(tmp_path / "first"), "second": LineDataset(moved)})
    assert same.fingerprint() == two.fingerprint()
    renamed = DatasetMixture({"first": LineDataset(tmp_path / "first"), "other": LineDataset(moved)})
    assert renamed.fingerprint() != two.fingerprint()


def test_run_data_weights_ranks_and_continuation(two: DatasetMixture, tmp_path: Path) -> None:
    config = _config(tmp_path)
    data = select_run_data(config, two)
    assert len(np.intersect1d(data.train, data.validation)) == 0 and len(data.validation)
    # Weighted sampling: dataset 0 has weight 3 although it has half as many lines.
    draws = np.array(list(itertools.islice(iter(training_sampler(config, data, 0, 1)), 4000)))
    share = float((two.index["dataset"][draws] == 0).mean())
    assert 0.72 < share < 0.78
    # Two ranks draw disjoint samples within a pass of each dataset.
    rank_draws = [
        set(itertools.islice(iter(training_sampler(config, data, rank, 2)), 10)) for rank in range(2)
    ]
    assert not rank_draws[0] & rank_draws[1]

    # Batches continue deterministically from any batch number (resume), records included.
    def sampler(start: int) -> DynamicBatchSampler:
        return DynamicBatchSampler(
            two.index,  # type: ignore[arg-type]
            training_sampler(config, data, 1, 2),
            training_limits(config),
            pool_size=16,
            seed=0,
            rank=1,
            start=start,
        )

    full = list(itertools.islice(iter(sampler(0)), 12))
    assert list(itertools.islice(iter(sampler(5)), 7)) == full[5:]
    loader = line_loader(two, sampler(5), LineCollator(24), workers=2)
    batches = list(itertools.islice(iter(loader), 3))
    assert [b.sample_ids for b in batches] == [tuple(two[s].line_id for s in batch) for batch in full[5:8]]


def test_evaluation_partition_covers_mixture_once(two: DatasetMixture) -> None:
    selected = two.select({"first": ["train", "val"], "second": ["val"]})
    parts = [evaluation_samples(selected, rank, 3) for rank in range(3)]
    assert np.array_equal(np.sort(np.concatenate(parts)), selected)


def test_run_data_errors(two: DatasetMixture, tmp_path: Path) -> None:
    overlap = load_config(
        None,
        [
            f"data.datasets=[{{name: first, path: {tmp_path / 'first'}, validation_splits: [train]}},"
            f" {{name: second, path: {tmp_path / 'second'}}}]"
        ],
    )
    with pytest.raises(ValueError, match="both training and validation"):
        select_run_data(overlap, two)
    nothing = _config(tmp_path, "data.max_pixels=10")
    with pytest.raises(ValueError):  # every line is too large for the limits, so nothing can be sampled
        select_run_data(nothing, two)
    subset = select_run_data(_config(tmp_path, "data.validation_lines=3"), two)
    assert len(subset.validation) == 3
    assert np.array_equal(
        subset.validation, select_run_data(_config(tmp_path, "data.validation_lines=3"), two).validation
    )


def test_crop_settings_must_describe_the_datasets(tmp_path: Path) -> None:
    from pero_training.config import CropConfig

    crop = CropConfig(margin_vertical=0.25).model_dump(mode="json")  # margins do not matter
    writer = ShardedLmdbWriter(tmp_path / "cropped", "png", settings={"crop": crop})
    write_units(synthetic_units(pages=3, sources=("a",)), writer)
    writer.close({})
    mixture = DatasetMixture({"cropped": LineDataset(tmp_path / "cropped")})
    datasets = f"data.datasets=[{{name: cropped, path: {tmp_path / 'cropped'}}}]"
    select_run_data(load_config(None, [datasets]), mixture)
    with pytest.raises(ValueError, match=r"vertical_scale 1\.15 vs 1\.3"):
        select_run_data(load_config(None, [datasets, "crop.vertical_scale=1.3"]), mixture)
    # Converted datasets keep the source's settings under source_settings (also through two conversions);
    # datasets recorded before crop.cropper existed count as curved-arc@1.
    legacy = {key: value for key, value in crop.items() if key != "cropper"}
    nested = {
        "converted_from": "b",
        "source_settings": {"converted_from": "a", "source_settings": {"crop": legacy}},
    }
    writer = ShardedLmdbWriter(tmp_path / "converted", "png", settings=nested)
    write_units(synthetic_units(pages=3, sources=("a",)), writer)
    writer.close({})
    converted = DatasetMixture({"converted": LineDataset(tmp_path / "converted")})
    datasets = f"data.datasets=[{{name: converted, path: {tmp_path / 'converted'}}}]"
    select_run_data(load_config(None, [datasets]), converted)
    with pytest.raises(ValueError, match=r"dataset converted .*height 48 vs 40"):
        select_run_data(
            load_config(None, [datasets, "crop.height=40", "preprocessing.line_height=40"]), converted
        )


def test_source_weights_within_a_dataset(two: DatasetMixture, tmp_path: Path) -> None:
    from pero_training.training.data import sampling_groups

    datasets = (
        f"data.datasets=[{{name: first, path: {tmp_path / 'first'}, weight: 1,"
        f" source_weights: {{a: 3, b: 1}}}}, {{name: second, path: {tmp_path / 'second'}, weight: 1}}]"
    )
    config = load_config(None, [datasets, "data.max_samples=4"])
    data = select_run_data(config, two)
    groups, weights = sampling_groups(config, data)
    assert weights == {1: 1.0, 2: 0.75, 3: 0.25}  # second as one group; first/a and first/b
    draws = np.array(list(itertools.islice(iter(training_sampler(config, data, 0, 1)), 8000)))
    names = np.array(two.sources)[two.index["source"][draws]]
    shares = {name: float((names == name).mean()) for name in ("first/a", "first/b", "second/a")}
    assert shares == pytest.approx({"first/a": 0.375, "first/b": 0.125, "second/a": 0.5}, abs=0.02)
    # Without source weights, the dataset is one group (the previous behaviour, same stream).
    plain = _config(tmp_path)
    groups, weights = sampling_groups(plain, select_run_data(plain, two))
    assert weights == {0: 3.0, 1: 1.0} and set(np.unique(groups).tolist()) == {0, 1}
    for weights_text, message in (("{a: 1}", "no source weight"), ("{a: 1, b: 1, c: 1}", "without training")):
        bad = load_config(
            None,
            [f"data.datasets=[{{name: first, path: {tmp_path / 'first'}, source_weights: {weights_text}}}]"],
        )
        with pytest.raises(ValueError, match=message):
            select_run_data(bad, two)
    with pytest.raises(Exception, match="positive"):
        load_config(None, ["data.datasets=[{name: first, path: x, source_weights: {a: 0}}]"])
