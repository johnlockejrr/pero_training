import json
from pathlib import Path

import numpy as np
import pytest

from pero_training.contracts import LineRecord
from pero_training.data.directory import (
    DatasetError,
    DirectoryDatasetWriter,
    image_path,
    read_directory_dataset,
    read_directory_units,
)
from pero_training.data.records import encode_image, record_metadata


def prepared(line_id: str, value: int = 0, text: str = "t") -> tuple[dict[str, object], bytes]:
    record = LineRecord(line_id, np.full((8, 10, 3), value, dtype=np.uint8), text)
    return record_metadata(record), encode_image(record.image, "png")


def written_dataset(path: Path) -> DirectoryDatasetWriter:
    writer = DirectoryDatasetWriter(path, "png")
    writer.write_unit("u1", [prepared("p1/l1", 10), prepared("p1/l2", 20)], {"written": 2})
    writer.write_unit("u2", [prepared("p2/l1", 30)], {"written": 1})
    return writer


def manifest_ids(path: Path) -> list[str]:
    return [json.loads(line)["line_id"] for line in (path / "manifest.jsonl").read_text().splitlines()]


def test_image_paths_are_injective() -> None:
    ids = ["a/b", "a%2Fb", "a_b", "a b", "a/./b", "a//b", "../x", "x" * 300, "x" * 300 + "y", "č/ř"]
    paths = [image_path(i, "png") for i in ids]
    assert len(set(paths)) == len(ids)
    assert all(".." not in p.split("/") and len(p.split("/")[-1]) < 255 for p in paths)


def test_duplicate_line_ids_are_rejected_without_overwriting(tmp_path: Path) -> None:
    writer = written_dataset(tmp_path / "out")
    original = (tmp_path / "out" / image_path("p1/l1", "png")).read_bytes()
    with pytest.raises(DatasetError, match="duplicate line ID 'p1/l1'"):
        writer.write_unit("u3", [prepared("p3/l1"), prepared("p1/l1", 99, "other text")], {})
    assert (tmp_path / "out" / image_path("p1/l1", "png")).read_bytes() == original
    assert not (tmp_path / "out" / image_path("p3/l1", "png")).exists()  # the failed unit is undone
    assert not (tmp_path / "out" / "pending.json").exists()
    with pytest.raises(DatasetError, match="duplicate line IDs"):
        writer.write_unit("u4", [prepared("p4/l1"), prepared("p4/l1")], {})
    with pytest.raises(DatasetError, match="already committed"):
        writer.write_unit("u1", [prepared("p5/l1")], {})
    writer.close({})
    assert [r.line_id for r in read_directory_dataset(tmp_path / "out")] == ["p1/l1", "p1/l2", "p2/l1"]


def test_duplicates_are_rejected_after_resume(tmp_path: Path) -> None:
    written_dataset(tmp_path / "out")
    resumed = DirectoryDatasetWriter(tmp_path / "out", "png", resume=True)
    with pytest.raises(DatasetError, match="duplicate line ID"):
        resumed.write_unit("u3", [prepared("p2/l1")], {})


def test_torn_manifest_entry_is_removed_on_resume(tmp_path: Path) -> None:
    writer = written_dataset(tmp_path / "out")
    del writer
    with (tmp_path / "out" / "manifest.jsonl").open("a") as manifest:
        manifest.write(json.dumps({"unit": "u3", "line_id": "p3/l1"}) + "\n")
        manifest.write('{"unit": "u3", "line_id": "p3/l')  # torn final write
    resumed = DirectoryDatasetWriter(tmp_path / "out", "png", resume=True)
    assert resumed.completed_units() == {"u1", "u2"}
    assert manifest_ids(tmp_path / "out") == ["p1/l1", "p1/l2", "p2/l1"]
    resumed.write_unit("u3", [prepared("p3/l1")], {})
    resumed.close({})
    assert len(list(read_directory_dataset(tmp_path / "out"))) == 4


def test_torn_completion_entry_is_removed_on_resume(tmp_path: Path) -> None:
    written_dataset(tmp_path / "out")
    out = tmp_path / "out"
    # The crash happened while committing u3: images and manifest entries written, completion torn.
    (out / "pending.json").write_text(json.dumps({"unit": "u3", "images": [image_path("p3/l1", "png")]}))
    (out / image_path("p3/l1", "png")).parent.mkdir(parents=True, exist_ok=True)
    (out / image_path("p3/l1", "png")).write_bytes(b"partial")
    with (out / "manifest.jsonl").open("a") as manifest:
        manifest.write(json.dumps({"unit": "u3", "line_id": "p3/l1"}) + "\n")
    with (out / "completed.jsonl").open("a") as done:
        done.write('{"unit": "u3", "writ')
    resumed = DirectoryDatasetWriter(out, "png", resume=True)
    assert resumed.completed_units() == {"u1", "u2"}
    assert not (out / image_path("p3/l1", "png")).exists()
    assert not (out / "pending.json").exists()
    assert manifest_ids(out) == ["p1/l1", "p1/l2", "p2/l1"]
    resumed.write_unit("u3", [prepared("p3/l1")], {})  # redone without a duplicate error


def test_committed_unit_with_leftover_pending_file_is_kept(tmp_path: Path) -> None:
    written_dataset(tmp_path / "out")
    out = tmp_path / "out"
    (out / "pending.json").write_text(json.dumps({"unit": "u2", "images": [image_path("p2/l1", "png")]}))
    resumed = DirectoryDatasetWriter(out, "png", resume=True)
    assert resumed.completed_units() == {"u1", "u2"}
    assert (out / image_path("p2/l1", "png")).exists()


@pytest.mark.parametrize("journal", ["manifest.jsonl", "completed.jsonl"])
def test_corruption_of_committed_entries_is_an_error(tmp_path: Path, journal: str) -> None:
    written_dataset(tmp_path / "out")
    path = tmp_path / "out" / journal
    lines = path.read_text().splitlines(keepends=True)
    lines[0] = lines[0][:10] + "\n"
    path.write_text("".join(lines))
    with pytest.raises(DatasetError, match="corrupted"):
        DirectoryDatasetWriter(tmp_path / "out", "png", resume=True)


def test_committed_records_after_uncommitted_ones_are_an_error(tmp_path: Path) -> None:
    written_dataset(tmp_path / "out")
    path = tmp_path / "out" / "manifest.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text(lines[0] + json.dumps({"unit": "u9", "line_id": "x"}) + "\n" + "".join(lines[1:]))
    with pytest.raises(DatasetError, match="corrupted"):
        DirectoryDatasetWriter(tmp_path / "out", "png", resume=True)


class Crash(BaseException):
    """Stands in for the process being killed."""


def crash_after_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    import pero_training.data.directory as directory

    write_atomic = directory.write_atomic

    def write_then_crash(path: Path, data: str) -> None:
        write_atomic(path, data)
        if path.name == "pending.json":
            raise Crash

    monkeypatch.setattr(directory, "write_atomic", write_then_crash)


def test_duplicate_is_rejected_before_pending_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    written_dataset(out)
    original = (out / image_path("p1/l1", "png")).read_bytes()
    writer = DirectoryDatasetWriter(out, "png", resume=True)
    crash_after_pending(monkeypatch)
    with pytest.raises(DatasetError, match="duplicate line ID 'p1/l1'"):
        writer.write_unit("u3", [prepared("p3/l1"), prepared("p1/l1", 99)], {})
    assert not (out / "pending.json").exists()
    monkeypatch.undo()
    DirectoryDatasetWriter(out, "png", resume=True)
    assert (out / image_path("p1/l1", "png")).read_bytes() == original


def test_crash_after_pending_journal_removes_only_the_pending_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    written_dataset(out)
    writer = DirectoryDatasetWriter(out, "png", resume=True)
    crash_after_pending(monkeypatch)
    with pytest.raises(Crash):
        writer.write_unit("u3", [prepared("p3/l1")], {})
    monkeypatch.undo()
    (out / image_path("p3/l1", "png")).parent.mkdir(parents=True, exist_ok=True)
    (out / image_path("p3/l1", "png")).write_bytes(b"partial")
    resumed = DirectoryDatasetWriter(out, "png", resume=True)
    assert not (out / image_path("p3/l1", "png")).exists()
    assert all((out / image_path(i, "png")).exists() for i in ["p1/l1", "p1/l2", "p2/l1"])
    resumed.write_unit("u3", [prepared("p3/l1")], {})


@pytest.mark.parametrize("cut", [5, "line"])
def test_damaged_final_committed_manifest_entry_is_an_error(tmp_path: Path, cut: object) -> None:
    out = tmp_path / "out"
    written_dataset(out)
    path = out / "manifest.jsonl"
    data = path.read_bytes()
    last = data.rstrip(b"\n").rfind(b"\n") + 1
    path.write_bytes(data[:last] if cut == "line" else data[:-5])
    assert not (out / "pending.json").exists()
    with pytest.raises(DatasetError, match="corrupted"):
        DirectoryDatasetWriter(out, "png", resume=True)


def test_completion_entries_record_manifest_size(tmp_path: Path) -> None:
    out = tmp_path / "out"
    writer = written_dataset(out)
    entries = list(writer.unit_stats())
    assert [e["records"] for e in entries] == [2, 1]
    assert entries[-1]["manifest_end"] == (out / "manifest.jsonl").stat().st_size


def test_other_format_versions_are_rejected(tmp_path: Path) -> None:
    out = tmp_path / "out"
    written_dataset(out).close({})
    assert len(list(read_directory_dataset(out))) == 3
    meta = json.loads((out / "dataset.json").read_text())
    for key in ("format_version", "record_format_version"):
        (out / "dataset.json").write_text(json.dumps({**meta, key: 1}))
        for read in (read_directory_dataset, read_directory_units):
            with pytest.raises(ValueError, match="prepare it again"):
                next(iter(read(out)))
    partial = tmp_path / "partial"
    DirectoryDatasetWriter(partial, "png")
    settings = json.loads((partial / "settings.json").read_text())
    (partial / "settings.json").write_text(json.dumps({**settings, "record_format_version": 1}))
    with pytest.raises(FileExistsError, match="record_format_version"):
        DirectoryDatasetWriter(partial, "png", resume=True)
