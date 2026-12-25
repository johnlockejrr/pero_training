"""Interface and helpers shared by dataset writers (directory and sharded LMDB formats)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

#: A prepared record: its metadata (see `pero_training.data.records.record_metadata`) and encoded image.
PreparedRecord = tuple[dict[str, Any], bytes]


class DatasetError(RuntimeError):
    """The dataset cannot be written, resumed or read consistently (duplicates, corruption, ...)."""


class DatasetWriter(Protocol):
    """Destination of prepared records. Records of one unit (e.g. a page) are committed together, so a
    resumed preparation can skip committed units and redo an interrupted one. Images arrive encoded in
    ``image_format``, so that encoding can run in parallel workers. Line IDs must be unique across the
    whole dataset; writers reject duplicates.
    """

    image_format: str

    def completed_units(self) -> set[str]: ...

    def write_unit(self, unit: str, records: Sequence[PreparedRecord], stats: dict[str, Any]) -> None: ...

    def unit_stats(self) -> Iterator[dict[str, Any]]: ...

    def close(self, info: dict[str, Any]) -> None: ...


def fsync_write(handle: Any, data: str) -> None:
    handle.write(data)
    handle.flush()
    os.fsync(handle.fileno())


def write_atomic(path: Path, data: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        fsync_write(handle, data)
    os.replace(temporary, path)


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    write_atomic(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def prepare_output(
    path: Path, resume: bool, settings: dict[str, Any], finished: str = "dataset.json"
) -> dict[str, Any]:
    """Create the output directory of a writer, or check that an interrupted one can be resumed with the
    same ``settings`` (stored in ``settings.json``). Returns the settings as JSON round-trips them.
    ``finished`` names the file whose presence marks a finished output."""
    if (path / finished).exists():
        raise FileExistsError(f"{path} already contains a finished {finished.removesuffix('.json')}")
    if path.exists() and any(path.iterdir()) and not resume:
        raise FileExistsError(f"{path} is not empty; use resume to continue an interrupted run")
    path.mkdir(parents=True, exist_ok=True)
    settings = json.loads(json.dumps(settings))
    settings_path = path / "settings.json"
    if settings_path.exists():
        previous = json.loads(settings_path.read_text(encoding="utf-8"))
        if previous != settings:
            keys = previous.keys() | settings.keys()
            changed = sorted(k for k in keys if previous.get(k) != settings.get(k))
            raise FileExistsError(
                f"cannot resume {path}: settings differ from the interrupted run ({', '.join(changed)})"
            )
    else:
        write_json_atomic(settings_path, settings)
    return dict(settings)
