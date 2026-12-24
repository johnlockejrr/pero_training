"""Directory datasets: one image file per line and a JSON Lines manifest.

Layout::

    dataset.json        format version, settings and summary (written when preparation completes)
    settings.json       preparation settings; a resumed run must use the same settings
    manifest.jsonl      one record (metadata + relative image path) per line, in preparation order
    completed.jsonl     committed units (pages, chunks of line lists) with their statistics
    pending.json        the unit being written, if any (exists only while writing or after a crash)
    images/<xx>/<line ID>.<ext>

Units are committed one at a time (see :meth:`DirectoryDatasetWriter.write_unit`), so an interrupted
preparation can be resumed: records of the interrupted unit are removed and the unit is redone.

This format is for fixtures, inspection and small datasets; training uses the sharded LMDB format
(`pero_training.data.lmdb`), written through the same `DatasetWriter` interface.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pero_training.contracts import LineRecord
from pero_training.data.records import RECORD_FORMAT_VERSION, decode_image, record_from_metadata
from pero_training.data.writing import (
    DatasetError,
    PreparedRecord,
    fsync_write,
    prepare_output,
    write_atomic,
    write_json_atomic,
)

__all__ = [
    "DIRECTORY_FORMAT_VERSION",
    "DatasetError",
    "DirectoryDatasetWriter",
    "PreparedRecord",
    "image_path",
    "read_directory_dataset",
    "read_directory_units",
]

DIRECTORY_FORMAT_VERSION = 2  # 2: records with crop margins
_MAX_NAME = 180


def image_path(line_id: str, extension: str) -> str:
    """Relative image path of a line: an injective function of the line ID (distinct IDs never share a
    path), readable for ordinary IDs, spread over 256 directories."""
    digest = hashlib.sha1(line_id.encode("utf-8")).hexdigest()
    name = quote(line_id, safe="-_.")
    if len(name) > _MAX_NAME:  # "%%" never occurs in quote() output, so this form cannot collide
        name = f"{name[: _MAX_NAME - 44]}%%{digest}"
    return f"images/{digest[:2]}/{name}.{extension}"


def _journal_lines(path: Path) -> Iterator[tuple[int, int, dict[str, Any] | None]]:
    """``(start offset, end offset, entry)`` of every line of a JSON Lines journal, streamed. ``entry`` is
    None for a line that is torn (no trailing newline) or not a JSON object with a ``unit``."""
    with path.open("rb") as handle:
        offset = 0
        for raw in handle:
            entry = None
            if raw.endswith(b"\n"):
                try:
                    parsed = json.loads(raw)
                    entry = parsed if isinstance(parsed, dict) and "unit" in parsed else None
                except (json.JSONDecodeError, UnicodeDecodeError):
                    entry = None
            yield offset, offset + len(raw), entry
            offset += len(raw)


def _truncate(path: Path, size: int) -> None:
    with path.open("r+b") as handle:
        handle.truncate(size)
        handle.flush()
        os.fsync(handle.fileno())


class DirectoryDatasetWriter:
    """Writes a directory dataset; with ``resume=True`` continues an interrupted preparation.

    The inputs of a resumed preparation must be unchanged; settings are checked, input contents are not.
    """

    def __init__(
        self,
        path: str | Path,
        image_format: str = "png",
        resume: bool = False,
        settings: dict[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.image_format = image_format
        self.settings = prepare_output(
            self.path,
            resume,
            {
                "format_version": DIRECTORY_FORMAT_VERSION,
                "record_format_version": RECORD_FORMAT_VERSION,
                "image_format": image_format,
                **(settings or {}),
            },
        )
        self._manifest_size = 0
        self._completed = self._recover()
        self._manifest = (self.path / "manifest.jsonl").open("a", encoding="utf-8")
        self._done = (self.path / "completed.jsonl").open("a", encoding="utf-8")

    # Recovery -----------------------------------------------------------------------------------------

    def _recover(self) -> set[str]:
        """Restore the state after the last committed unit and return the committed units.

        ``completed.jsonl`` is the commit log: only its last line may be damaged (a torn append), and
        each entry records the manifest size after its unit (``manifest_end``). The manifest up to the
        last committed size must be intact and list exactly the committed records; whatever follows
        belongs to the interrupted unit and is removed, with the images named in ``pending.json``.
        Anything else is corruption and raises :class:`DatasetError` rather than being repaired.
        """
        completed: set[str] = set()
        manifest_end = 0
        records = 0
        done_path = self.path / "completed.jsonl"
        if done_path.exists():
            keep = 0
            damaged_line: int | None = None
            for number, (_, end, entry) in enumerate(_journal_lines(done_path), start=1):
                if damaged_line is not None or (entry is not None and "manifest_end" not in entry):
                    raise DatasetError(f"{done_path} is corrupted at line {damaged_line or number}")
                if entry is None:
                    damaged_line = number  # acceptable only as the last line: a torn append
                    continue
                completed.add(str(entry["unit"]))
                manifest_end = int(entry["manifest_end"])
                records += int(entry["records"])
                keep = end
            if keep < done_path.stat().st_size:
                _truncate(done_path, keep)

        manifest_path = self.path / "manifest.jsonl"
        size = manifest_path.stat().st_size if manifest_path.exists() else 0
        if size < manifest_end:
            raise DatasetError(f"{manifest_path} is shorter than its committed records; it is corrupted")
        if manifest_end:
            count = 0
            for number, (_, end, entry) in enumerate(_journal_lines(manifest_path), start=1):
                if end > manifest_end:
                    raise DatasetError(
                        f"{manifest_path} is corrupted: committed data ends inside line {number}"
                    )
                if entry is None or str(entry["unit"]) not in completed:
                    raise DatasetError(f"{manifest_path} is corrupted at line {number}")
                count += 1
                if end == manifest_end:
                    break
            if count != records:
                raise DatasetError(
                    f"{manifest_path} is corrupted: {count} committed records, expected {records}"
                )
        if size > manifest_end:
            _truncate(manifest_path, manifest_end)
        self._manifest_size = manifest_end

        pending_path = self.path / "pending.json"
        if pending_path.exists():  # written atomically, so it is complete if it exists
            pending = json.loads(pending_path.read_text(encoding="utf-8"))
            if pending["unit"] not in completed:
                # Safe: write_unit checks that none of these paths exists before writing pending.json.
                for relative in pending["images"]:
                    (self.path / relative).unlink(missing_ok=True)
            pending_path.unlink()
        return completed

    # Writing ------------------------------------------------------------------------------------------

    def completed_units(self) -> set[str]:
        return set(self._completed)

    def write_unit(self, unit: str, records: Sequence[PreparedRecord], stats: dict[str, Any]) -> None:
        """Commit the records of one unit (a single writer per dataset is assumed).

        Protocol: check that no image path exists (an existing one means a duplicate line ID); write
        ``pending.json`` with the unit and its image paths, so that recovery deletes only files of this
        unit; create the images exclusively; append and sync the manifest entries, then the completion
        entry with the new manifest size; remove ``pending.json``.
        """
        if unit in self._completed:
            raise DatasetError(f"unit {unit!r} is already committed (duplicate unit ID)")
        paths = [image_path(metadata["line_id"], self.image_format) for metadata, _ in records]
        if len(set(paths)) != len(paths):
            ids = [metadata["line_id"] for metadata, _ in records]
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            raise DatasetError(f"unit {unit!r} contains duplicate line IDs: {duplicates[:5]}")
        for relative, (metadata, _) in zip(paths, records, strict=True):
            if (self.path / relative).exists():
                raise DatasetError(
                    f"duplicate line ID {metadata['line_id']!r} in unit {unit!r}: "
                    "an earlier unit already wrote it"
                )
        pending_path = self.path / "pending.json"
        write_atomic(pending_path, json.dumps({"unit": unit, "images": paths}, ensure_ascii=False))
        created: list[Path] = []
        try:
            for relative, (_, image) in zip(paths, records, strict=True):
                target = self.path / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as handle:  # exclusive creation stays as a guard
                    created.append(target)
                    handle.write(image)
        except BaseException:
            for target in created:
                target.unlink(missing_ok=True)
            pending_path.unlink(missing_ok=True)
            raise
        entries = "".join(
            json.dumps({"unit": unit, "image": relative, **metadata}, ensure_ascii=False) + "\n"
            for relative, (metadata, _) in zip(paths, records, strict=True)
        )
        fsync_write(self._manifest, entries)
        self._manifest_size += len(entries.encode("utf-8"))
        commit = {"unit": unit, "records": len(records), "manifest_end": self._manifest_size, **stats}
        fsync_write(self._done, json.dumps(commit, ensure_ascii=False) + "\n")
        self._completed.add(unit)
        pending_path.unlink()

    def unit_stats(self) -> Iterator[dict[str, Any]]:
        """Statistics of all committed units, including those of earlier (resumed) runs, streamed."""
        self._done.flush()
        with (self.path / "completed.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)

    def close(self, info: dict[str, Any]) -> None:
        self._manifest.close()
        self._done.close()
        meta = {
            "format": "pero-training-directory",
            "format_version": DIRECTORY_FORMAT_VERSION,
            "record_format_version": RECORD_FORMAT_VERSION,
            "settings": self.settings,
            **info,
        }
        write_json_atomic(self.path / "dataset.json", meta)


def _check_finished(root: Path) -> None:
    """Raise unless ``root`` is a finished directory dataset of the supported format versions."""
    meta_path = root / "dataset.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{root} is not a finished directory dataset (no dataset.json)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    versions = (meta.get("format_version"), meta.get("record_format_version"))
    if versions != (DIRECTORY_FORMAT_VERSION, RECORD_FORMAT_VERSION):
        raise ValueError(
            f"{root}: unsupported directory dataset version {versions[0]!r} (records {versions[1]!r}); "
            f"supported: {DIRECTORY_FORMAT_VERSION} (records {RECORD_FORMAT_VERSION}); prepare it again"
        )


def read_directory_dataset(path: str | Path) -> Iterator[LineRecord]:
    """Records of a finished directory dataset, in manifest order (images are decoded lazily)."""
    root = Path(path)
    _check_finished(root)
    with (root / "manifest.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            entry = json.loads(line)
            image = decode_image((root / entry["image"]).read_bytes())
            yield record_from_metadata(entry, image)


def read_directory_units(path: str | Path) -> Iterator[tuple[str, list[PreparedRecord], dict[str, Any]]]:
    """Units of a finished directory dataset as ``(unit, prepared records, unit statistics)``, in commit
    order, with images as stored (not re-encoded); used to convert datasets to other formats."""
    root = Path(path)
    _check_finished(root)
    with (
        (root / "manifest.jsonl").open(encoding="utf-8") as manifest,
        (root / "completed.jsonl").open(encoding="utf-8") as done,
    ):
        entries = (json.loads(line) for line in manifest)
        pending = next(entries, None)
        for line in done:
            commit = json.loads(line)
            unit = commit.pop("unit")
            count = commit.pop("records")
            commit.pop("manifest_end")
            records: list[PreparedRecord] = []
            for _ in range(count):
                if pending is None or pending["unit"] != unit:
                    raise DatasetError(f"{root}: manifest does not match the committed unit {unit!r}")
                metadata = {k: v for k, v in pending.items() if k not in ("unit", "image")}
                records.append((metadata, (root / pending["image"]).read_bytes()))
                pending = next(entries, None)
            yield unit, records, commit
        if pending is not None:
            raise DatasetError(f"{root}: manifest has records of no committed unit")
