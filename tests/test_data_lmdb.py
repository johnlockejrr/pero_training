import json
import pickle
from pathlib import Path
from typing import Any

import lmdb
import numpy as np
import pytest

from pero_training.cli import main
from pero_training.data import index as index_module
from pero_training.data import lmdb as lmdb_module
from pero_training.data.directory import DirectoryDatasetWriter
from pero_training.data.index import IndexFlags, region_hash, runs, string_hash
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter, write_units
from pero_training.data.records import decode_image
from pero_training.data.writing import DatasetError
from pero_training.prepare.pipeline import Grouping, prepare_line_lists
from pero_training.testing.datasets import synthetic_record, synthetic_units


def write_dataset(path: Path, units: list[Any] | None = None, **kwargs: Any) -> LineDataset:
    writer = ShardedLmdbWriter(path, "png", **kwargs)
    write_units(units if units is not None else synthetic_units(), writer)
    writer.close({"note": "test"})
    return LineDataset(path)


def contents(dataset: LineDataset) -> list[tuple[dict[str, Any], bytes]]:
    return [dataset.raw(i) for i in range(len(dataset))]


def test_records_and_index_round_trip(tmp_path: Path) -> None:
    units = synthetic_units()
    dataset = write_dataset(tmp_path / "ds", units)
    expected = [record for _, records, _ in units for record in records]
    assert len(dataset) == len(expected) == 30
    assert contents(dataset) == expected
    record = dataset[3]
    assert record.line_id == "doc0-p0/l3" and record.reading_order == 3
    assert np.array_equal(record.image, decode_image(expected[3][1]))

    index = dataset.index
    metadata = [m for m, _ in expected]
    # The index holds plain crop sizes; the stored images include the margins.
    assert index["width"].tolist() == [m["width"] - 2 * m["margins"][1] for m in metadata]
    assert index["height"].tolist() == [m["height"] - 2 * m["margins"][0] for m in metadata]
    assert index["margin_rows"].tolist() == [m["margins"][0] for m in metadata]
    assert index["margin_columns"].tolist() == [m["margins"][1] for m in metadata]
    assert index["margin_rows"][10] == 2 and dataset[10].margins == (2, 3)
    assert dataset[10].plain_image().shape[:2] == (index["height"][10], index["width"][10])
    assert index["text_length"].tolist() == [len(m["text"]) for m in metadata]
    assert index["reading_order"].tolist() == [m["reading_order"] for m in metadata]
    assert index["page_number"].tolist() == [m["page_number"] for m in metadata]
    assert record.region_id == "r1" and record.page_number == 0
    starts, ends = runs(index["region"])  # regions of three lines, cut at page ends
    assert starts.tolist()[:4] == [0, 3, 5, 8] and len(starts) == 12
    assert index["region"][0] == region_hash("doc0-p0", "r0") != index["region"][5]
    assert [dataset.sources[s] for s in index["source"]] == [m["source"] for m in metadata]
    assert [dataset.splits[s] for s in index["split"]] == [m["split"] for m in metadata]
    assert index.has_flags(IndexFlags.FULLY_ALIGNED).tolist() == ["alignment" in m for m in metadata]
    assert index["line_hash"][7] == string_hash("doc0-p1/l2")
    starts, ends = runs(index["page"])  # lines of a page are contiguous, in reading order
    assert starts.tolist() == list(range(0, 30, 5)) and ends.tolist() == list(range(5, 31, 5))
    assert len(np.unique(index["document"])) == 3
    assert isinstance(index["width"], np.memmap)
    assert dataset.meta["note"] == "test" and dataset.meta["length"] == 30


def test_opening_reads_nothing_and_datasets_pickle(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path / "ds")
    shard = str((tmp_path / "ds" / "shards" / "00000.lmdb").resolve())
    reopened = LineDataset(tmp_path / "ds")
    assert shard not in lmdb_module._READERS and reopened.index._columns == {}
    reopened[0]
    assert shard in lmdb_module._READERS
    copy = pickle.loads(pickle.dumps(reopened))
    assert copy.index._columns == {}
    assert copy.raw(29) == dataset.raw(29)
    reopened.close()
    assert shard not in lmdb_module._READERS
    assert copy.raw(29) == dataset.raw(29)  # reopened on demand
    assert dataset.find("doc2-p5/l4") == 29 and dataset.find("missing") is None
    with pytest.raises(IndexError):
        dataset.raw(30)


def test_sharded_and_single_shard_datasets_are_identical(tmp_path: Path) -> None:
    single = write_dataset(tmp_path / "single")
    sharded = write_dataset(tmp_path / "sharded", shard_bytes=8192)
    assert len(single.meta["shards"]) == 1
    assert len(sharded.meta["shards"]) > 2
    assert sum(s["records"] for s in sharded.meta["shards"]) == 30
    assert contents(sharded) == contents(single)
    for column in ("width", "text_length", "page", "line_hash", "flags"):
        assert np.array_equal(single.index[column], sharded.index[column])
    assert not list((tmp_path / "sharded" / "shards").glob("*-lock"))


def test_resume_after_interruption_matches_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    units = synthetic_units()
    reference = write_dataset(tmp_path / "reference", units, shard_bytes=8192)

    writer = ShardedLmdbWriter(tmp_path / "ds", "png", shard_bytes=8192)
    write_units(units[:3], writer)
    calls = {"n": 0}
    encode = lmdb_module.encode_record

    def failing_encode(metadata: dict[str, Any], image: bytes) -> bytes:
        calls["n"] += 1
        if calls["n"] == 3:  # inside the transaction of the fourth unit
            raise KeyboardInterrupt
        return encode(metadata, image)

    monkeypatch.setattr(lmdb_module, "encode_record", failing_encode)
    with pytest.raises(KeyboardInterrupt):
        writer.write_unit(*units[3])
    monkeypatch.setattr(lmdb_module, "encode_record", encode)
    del writer  # abandoned without close, as after a crash

    with pytest.raises(FileExistsError, match="not empty"):
        ShardedLmdbWriter(tmp_path / "ds", "png")
    resumed = ShardedLmdbWriter(tmp_path / "ds", "png", resume=True, shard_bytes=8192)
    assert resumed.completed_units() == {u for u, _, _ in units[:3]}
    assert write_units(units, resumed) == 3
    assert [s["unit"] for s in resumed.unit_stats()] == [u for u, _, _ in units]
    resumed.close({"note": "test"})
    dataset = LineDataset(tmp_path / "ds")
    assert contents(dataset) == contents(reference)
    assert np.array_equal(dataset.index["shard"], reference.index["shard"])
    with pytest.raises(FileExistsError, match="finished"):
        ShardedLmdbWriter(tmp_path / "ds", "png", resume=True)


def test_resume_refuses_changed_settings(tmp_path: Path) -> None:
    ShardedLmdbWriter(tmp_path / "ds", "png", settings={"crop": 48})
    with pytest.raises(FileExistsError, match="settings differ"):
        ShardedLmdbWriter(tmp_path / "ds", "png", resume=True, settings={"crop": 64})


def test_other_format_versions_are_rejected(tmp_path: Path) -> None:
    write_dataset(tmp_path / "ds")
    meta_path = tmp_path / "ds" / "dataset.json"
    meta = json.loads(meta_path.read_text())
    for key in ("format_version", "record_format_version"):
        meta_path.write_text(json.dumps({**meta, key: 1}))
        with pytest.raises(ValueError, match="prepare it again"):
            LineDataset(tmp_path / "ds")
    # An interrupted run of an older version cannot be resumed, whatever its other settings.
    ShardedLmdbWriter(tmp_path / "partial", "png")
    settings_path = tmp_path / "partial" / "settings.json"
    settings_path.write_text(json.dumps({**json.loads(settings_path.read_text()), "format_version": 1}))
    with pytest.raises(FileExistsError, match="format_version"):
        ShardedLmdbWriter(tmp_path / "partial", "png", resume=True)


def test_duplicate_line_ids_are_rejected(tmp_path: Path) -> None:
    writer = ShardedLmdbWriter(tmp_path / "ds", "png")
    with pytest.raises(DatasetError, match="duplicate line IDs"):
        writer.write_unit("u1", [synthetic_record("a"), synthetic_record("a")], {})
    writer.write_unit("u1", [synthetic_record("a"), synthetic_record("b")], {})
    with pytest.raises(DatasetError, match="already committed"):
        writer.write_unit("u1", [synthetic_record("c")], {})
    writer.write_unit("u2", [synthetic_record("c"), synthetic_record("b", text="other")], {})
    with pytest.raises(DatasetError, match=r"1 duplicate line IDs \(e.g. \['b'\]\)"):
        writer.close({})
    assert not (tmp_path / "ds" / "dataset.json").exists()


def test_hash_collisions_are_not_reported_as_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_module, "string_hash", lambda value: 0 if value is None else 7)
    dataset = write_dataset(tmp_path / "ds")
    assert len(dataset) == 30
    assert dataset.find("doc1-p2/l1") == 11


def test_conversion_from_directory_keeps_records(tmp_path: Path) -> None:
    units = synthetic_units()
    directory = DirectoryDatasetWriter(tmp_path / "dir", "png")
    for unit in units:
        directory.write_unit(*unit)
    directory.close({"totals": {}})
    assert main(["data", "convert", str(tmp_path / "dir"), "--output", str(tmp_path / "ds")]) == 0
    dataset = LineDataset(tmp_path / "ds")
    assert contents(dataset) == [record for _, records, _ in units for record in records]
    assert dataset.meta["image_format"] == "png"


def test_legacy_image_lmdb_import(tmp_path: Path) -> None:
    images = lmdb.open(str(tmp_path / "legacy.lmdb"), map_size=1 << 24)
    names = ["page1-l1.png", "page1-l2.png", "page2-l1.png"]
    with images.begin(write=True) as txn:
        for number, name in enumerate(names):
            txn.put(name.encode(), synthetic_record(name, width=20 + number)[1])
    images.close()
    listing = tmp_path / "lines.txt"
    listing.write_text("".join(f"{n} text {i}\n" for i, n in enumerate(names)) + "missing.png gone\n")
    writer = ShardedLmdbWriter(tmp_path / "ds", "png")
    summary = prepare_line_lists(
        [str(listing)],
        None,
        writer,
        Grouping(source="legacy", document_pattern=r"^(page\d+)"),
        images_lmdb=tmp_path / "legacy.lmdb",
    )
    assert summary["written"] == 3 and summary["skipped"] == {"unreadable_image": 1}
    writer.close({})
    dataset = LineDataset(tmp_path / "ds")
    assert [dataset[i].line_id for i in range(3)] == ["page1-l1", "page1-l2", "page2-l1"]
    assert dataset[2].text == "text 2" and dataset[2].document_id == "page2"
    assert dataset.index["width"].tolist() == [20, 21, 22]


def test_stats_and_validation_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_dataset(tmp_path / "ds")
    assert main(["data", "stats", str(tmp_path / "ds"), "--validate"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["lines"] == 30 and stats["pages"] == 6 and stats["documents"] == 3
    assert stats["sources"] == {"a": 15, "b": 15}
    assert stats["splits"] == {"train": 20, "val": 10}
    assert stats["alignment"]["fully_aligned"] == 18
    assert stats["validation"] == {"records": 30, "problems": 0, "messages": []}

    # A record whose content disagrees with its index row is reported.
    dataset = LineDataset(tmp_path / "ds")
    metadata, image = dataset.raw(3)  # not aligned
    dataset.close()
    env = lmdb.open(str(tmp_path / "ds" / "shards" / "00000.lmdb"), subdir=False)
    with env.begin(write=True) as txn:
        record = lmdb_module.encode_record({**metadata, "text": "changed text"}, image)
        txn.put(b"r" + (3).to_bytes(4, "big"), record)
    env.close()
    assert main(["data", "stats", str(tmp_path / "ds"), "--validate"]) == 1
    validation = json.loads(capsys.readouterr().out)["validation"]
    assert validation["problems"] == 1
    assert "text_length" in validation["messages"][0]


def test_benchmark_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_dataset(tmp_path / "ds")
    arguments = ["data", "benchmark", str(tmp_path / "ds"), "--batches", "5", "--max-samples", "4"]
    assert main([*arguments, "--split", "train", "--cold"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selected_lines"] == 20 and result["batches"] == 5
    assert 0 <= result["padding_fraction"] < 1
    assert result["cold_cache_bytes_evicted"] > 0


def test_cli_reports_missing_datasets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["data", "stats", str(tmp_path / "missing")]) == 2
    assert main(["data", "convert", str(tmp_path / "missing"), "--output", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().err.count("error:") == 2


def test_validation_detects_duplicate_and_missing_record_references(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_dataset(tmp_path / "ds")
    keys = np.load(tmp_path / "ds" / "index" / "key.npy")
    keys[6] = keys[5]  # rows 5 and 6 now reference the same record; record 6 is no longer referenced
    np.save(tmp_path / "ds" / "index" / "key.npy", keys)
    for column in (
        "width",
        "height",
        "text_length",
        "nfc_length",
        "reading_order",
        "flags",
        "alignment",
        "line_hash",
    ):
        values = np.load(tmp_path / "ds" / "index" / f"{column}.npy")
        values[6] = values[5]  # make row 6 consistent with the record it references
        np.save(tmp_path / "ds" / "index" / f"{column}.npy", values)
    assert main(["data", "stats", str(tmp_path / "ds"), "--validate"]) == 1
    validation = json.loads(capsys.readouterr().out)["validation"]
    assert validation["problems"] == 2
    assert "sample 6: references the same record as sample 5" in validation["messages"][0]
    assert "record 6 of shard 0 is not referenced by any index row" in validation["messages"][1]


def test_content_fingerprint_identifies_records(tmp_path: Path) -> None:
    from pero_training.data.lmdb import add_content_fingerprint, compute_content_fingerprint
    from pero_training.data.mixture import DatasetMixture

    units = synthetic_units()
    first = write_dataset(tmp_path / "first", units)
    assert first.content_fingerprint is not None
    assert compute_content_fingerprint(first.path) == first.content_fingerprint
    # Another shard layout of the same records has the same fingerprint.
    sharded = write_dataset(tmp_path / "sharded", units, shard_bytes=1)
    assert len(sharded.meta["shards"]) > 1 and sharded.content_fingerprint == first.content_fingerprint
    # A rebuild with one changed character: identical dataset.json except the fingerprint.
    changed_units = [(u, [(dict(m), i) for m, i in records], s) for u, records, s in units]
    metadata = changed_units[2][1][1][0]
    metadata["text"] = "y" + metadata["text"][1:]
    changed = write_dataset(tmp_path / "changed", changed_units)
    assert changed.content_fingerprint != first.content_fingerprint
    strip = {"content_fingerprint", "shards"}
    assert {k: v for k, v in changed.meta.items() if k not in strip} == {
        k: v for k, v in first.meta.items() if k not in strip
    }
    assert [s["records"] for s in changed.meta["shards"]] == [s["records"] for s in first.meta["shards"]]

    # A dataset finished without a fingerprint cannot be trained on until one is added explicitly.
    meta_path = first.path / "dataset.json"
    meta = json.loads(meta_path.read_text())
    expected = meta.pop("content_fingerprint")
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="data fingerprint"):
        DatasetMixture({"first": LineDataset(first.path)}).fingerprint()
    assert main(["data", "fingerprint", str(first.path)]) == 0
    assert LineDataset(first.path).content_fingerprint == expected
    assert add_content_fingerprint(first.path) == expected  # verified, unchanged
    meta = json.loads(meta_path.read_text())
    meta["content_fingerprint"] = "0" * 32
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(DatasetError, match="do not match"):
        add_content_fingerprint(first.path)
