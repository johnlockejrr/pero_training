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

This format is for fixtures, inspection and small datasets; large training sets use the sharded LMDB
format (#2), which is written through the same :class:`DatasetWriter` interface.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

from pero_training.contracts import LineRecord
from pero_training.data.records import RECORD_FORMAT_VERSION, decode_image, record_from_metadata

DIRECTORY_FORMAT_VERSION = 1
_MAX_NAME = 180

#: A prepared record: its metadata (see `pero_training.data.records.record_metadata`) and encoded image.
PreparedRecord = tuple[dict[str, Any], bytes]


class DatasetError(RuntimeError):
    """The dataset cannot be written or resumed consistently (duplicates, corrupted journal, ...)."""


class DatasetWriter(Protocol):
    """Destination of prepared records. Records of one unit (e.g. a page) are committed together, so a
    resumed preparation can skip committed units and redo an interrupted one. Images arrive encoded in
    ``image_format``, so that encoding can run in parallel workers. Line IDs must be unique across the
    whole dataset; writers reject duplicates.
    """

    image_format: str

    def completed_units(self) -> set[str]: ...

    def write_unit(self, unit: str, records: Sequence[PreparedRecord], stats: dict[str, Any]) -> None: ...

    def close(self, info: dict[str, Any]) -> None: ...


def image_path(line_id: str, extension: str) -> str:
    """Relative image path of a line: an injective function of the line ID (distinct IDs never share a
    path), readable for ordinary IDs, spread over 256 directories."""
    digest = hashlib.sha1(line_id.encode("utf-8")).hexdigest()
    name = quote(line_id, safe="-_.")
    if len(name) > _MAX_NAME:  # "%%" never occurs in quote() output, so this form cannot collide
        name = f"{name[: _MAX_NAME - 44]}%%{digest}"
    return f"images/{digest[:2]}/{name}.{extension}"


def _fsync_write(handle: Any, data: str) -> None:
    handle.write(data)
    handle.flush()
    os.fsync(handle.fileno())


def _write_atomic(path: Path, data: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        _fsync_write(handle, data)
    os.replace(temporary, path)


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
        if (self.path / "dataset.json").exists():
            raise FileExistsError(f"{self.path} already contains a finished dataset")
        if self.path.exists() and any(self.path.iterdir()) and not resume:
            raise FileExistsError(f"{self.path} is not empty; use resume to continue an interrupted run")
        self.path.mkdir(parents=True, exist_ok=True)
        self.settings = json.loads(json.dumps({"image_format": image_format, **(settings or {})}))
        settings_path = self.path / "settings.json"
        if settings_path.exists():
            previous = json.loads(settings_path.read_text(encoding="utf-8"))
            if previous != self.settings:
                keys = previous.keys() | self.settings.keys()
                changed = sorted(k for k in keys if previous.get(k) != self.settings.get(k))
                raise FileExistsError(
                    f"cannot resume {self.path}: settings differ from the interrupted run "
                    f"({', '.join(changed)})"
                )
        else:
            _write_atomic(settings_path, json.dumps(self.settings, ensure_ascii=False, indent=2) + "\n")
        self._completed = self._recover()
        self._manifest = (self.path / "manifest.jsonl").open("a", encoding="utf-8")
        self._done = (self.path / "completed.jsonl").open("a", encoding="utf-8")

    # Recovery -----------------------------------------------------------------------------------------

    @staticmethod
    def _recover_journal(path: Path, committed: set[str] | None) -> set[str]:
        """Validate a journal, truncate its torn or uncommitted tail, and return the units it lists.

        ``completed.jsonl`` (``committed=None``): only the last line may be damaged (a torn write).
        ``manifest.jsonl``: records of committed units must form a prefix; the rest belongs to the
        interrupted unit and is removed, and only its last line may be damaged. Damage anywhere else
        is corruption of committed data and raises :class:`DatasetError`.
        """
        if not path.exists():
            return set()
        units: set[str] = set()
        keep = 0  # end offset of the committed prefix
        in_tail = False  # inside the records of the interrupted unit
        damaged_line: int | None = None
        for number, (_, end, entry) in enumerate(_journal_lines(path), start=1):
            if damaged_line is not None:  # a damaged line is acceptable only as the very last one
                raise DatasetError(f"{path} is corrupted at line {damaged_line}; it cannot be resumed")
            if entry is None:
                damaged_line = number
                continue
            unit = str(entry["unit"])
            if committed is None or unit in committed:
                if in_tail:
                    raise DatasetError(f"{path}: records of committed unit {unit!r} follow uncommitted ones")
                units.add(unit)
                keep = end
            else:
                in_tail = True
        if keep < path.stat().st_size:
            _truncate(path, keep)
        return units

    def _recover(self) -> set[str]:
        completed = self._recover_journal(self.path / "completed.jsonl", None)
        self._recover_journal(self.path / "manifest.jsonl", completed)
        pending_path = self.path / "pending.json"
        if pending_path.exists():  # written atomically, so it is complete if it exists
            pending = json.loads(pending_path.read_text(encoding="utf-8"))
            if pending["unit"] not in completed:
                for relative in pending["images"]:
                    (self.path / relative).unlink(missing_ok=True)
            pending_path.unlink()
        return completed

    # Writing ------------------------------------------------------------------------------------------

    def completed_units(self) -> set[str]:
        return set(self._completed)

    def write_unit(self, unit: str, records: Sequence[PreparedRecord], stats: dict[str, Any]) -> None:
        """Commit the records of one unit.

        Protocol: ``pending.json`` names the unit and its image paths; images are created exclusively
        (an existing file means a duplicate line ID); the manifest entries and then the completion entry
        are appended and synced; ``pending.json`` is removed. Recovery undoes an uncommitted unit.
        """
        if unit in self._completed:
            raise DatasetError(f"unit {unit!r} is already committed (duplicate unit ID)")
        paths = [image_path(metadata["line_id"], self.image_format) for metadata, _ in records]
        if len(set(paths)) != len(paths):
            ids = [metadata["line_id"] for metadata, _ in records]
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            raise DatasetError(f"unit {unit!r} contains duplicate line IDs: {duplicates[:5]}")
        pending_path = self.path / "pending.json"
        _write_atomic(pending_path, json.dumps({"unit": unit, "images": paths}, ensure_ascii=False))
        created: list[Path] = []
        try:
            for relative, (metadata, image) in zip(paths, records, strict=True):
                target = self.path / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with target.open("xb") as handle:
                        created.append(target)
                        handle.write(image)
                except FileExistsError:
                    raise DatasetError(
                        f"duplicate line ID {metadata['line_id']!r} in unit {unit!r}: "
                        "an earlier unit already wrote it"
                    ) from None
        except BaseException:
            for target in created:
                target.unlink(missing_ok=True)
            pending_path.unlink(missing_ok=True)
            raise
        entries = "".join(
            json.dumps({"unit": unit, "image": relative, **metadata}, ensure_ascii=False) + "\n"
            for relative, (metadata, _) in zip(paths, records, strict=True)
        )
        _fsync_write(self._manifest, entries)
        _fsync_write(self._done, json.dumps({"unit": unit, **stats}, ensure_ascii=False) + "\n")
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
        _write_atomic(self.path / "dataset.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def read_directory_dataset(path: str | Path) -> Iterator[LineRecord]:
    """Records of a finished directory dataset, in manifest order (images are decoded lazily)."""
    root = Path(path)
    meta_path = root / "dataset.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{root} is not a finished directory dataset (no dataset.json)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format_version") != DIRECTORY_FORMAT_VERSION:
        raise ValueError(f"unsupported directory dataset version {meta.get('format_version')!r}")
    with (root / "manifest.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            entry = json.loads(line)
            image = decode_image((root / entry["image"]).read_bytes())
            yield record_from_metadata(entry, image)
