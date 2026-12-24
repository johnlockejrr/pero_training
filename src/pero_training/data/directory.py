"""Directory datasets: one image file per line and a JSON Lines manifest.

Layout::

    dataset.json        format version, preparation config and summary (written on completion)
    manifest.jsonl      one record (metadata + relative image path) per line, in preparation order
    images/...          line images (png or jpg)
    settings.json       preparation settings; a resumed run must use the same settings
    completed.jsonl     units (pages, chunks of line lists) whose records are completely written, with
                        their statistics (for resume and the final summary)

This format is for fixtures, inspection and small datasets; large training sets use the sharded LMDB
format (#2), which is written through the same :class:`DatasetWriter` interface.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

from pero_training.contracts import LineRecord
from pero_training.data.records import RECORD_FORMAT_VERSION, decode_image, record_from_metadata

DIRECTORY_FORMAT_VERSION = 1


#: A prepared record: its metadata (see `pero_training.data.records.record_metadata`) and encoded image.
PreparedRecord = tuple[dict[str, Any], bytes]


class DatasetWriter(Protocol):
    """Destination of prepared records. Records of one unit (e.g. a page) are written together, so a
    resumed preparation can skip completed units and redo interrupted ones. Images arrive encoded in
    ``image_format``, so that encoding can run in parallel workers.
    """

    image_format: str

    def completed_units(self) -> set[str]: ...

    def write_unit(self, unit: str, records: Sequence[PreparedRecord], stats: dict[str, Any]) -> None: ...

    def close(self, info: dict[str, Any]) -> None: ...


def _safe_relative(line_id: str, extension: str) -> str:
    parts = [part for part in line_id.replace("\\", "/").split("/") if part not in ("", ".", "..")]
    return "/".join(parts) + f".{extension}"


class DirectoryDatasetWriter:
    """Writes a directory dataset; with ``resume=True`` continues an interrupted preparation."""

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
                changed = sorted(
                    k
                    for k in previous.keys() | self.settings.keys()
                    if previous.get(k) != self.settings.get(k)
                )
                raise FileExistsError(
                    f"cannot resume {self.path}: settings differ from the interrupted run "
                    f"({', '.join(changed)})"
                )
        else:
            settings_path.write_text(
                json.dumps(self.settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        self._completed = self._load_completed()
        self._drop_incomplete_units()
        self._manifest = (self.path / "manifest.jsonl").open("a", encoding="utf-8")
        self._done = (self.path / "completed.jsonl").open("a", encoding="utf-8")

    def _load_completed(self) -> set[str]:
        done = self.path / "completed.jsonl"
        if not done.exists():
            return set()
        return {json.loads(line)["unit"] for line in done.read_text(encoding="utf-8").splitlines() if line}

    def _drop_incomplete_units(self) -> None:
        """Remove manifest entries of units that were not completed (interrupted mid-unit)."""
        manifest = self.path / "manifest.jsonl"
        if not manifest.exists():
            return
        lines = manifest.read_text(encoding="utf-8").splitlines(keepends=True)
        kept = [line for line in lines if line.strip() and json.loads(line)["unit"] in self._completed]
        if len(kept) != len(lines):
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text("".join(kept), encoding="utf-8")
            os.replace(temporary, manifest)

    def completed_units(self) -> set[str]:
        return set(self._completed)

    def write_unit(self, unit: str, records: Sequence[PreparedRecord], stats: dict[str, Any]) -> None:
        """Write the records of one unit and mark it completed with its statistics."""
        for metadata, image in records:
            relative = Path("images") / _safe_relative(metadata["line_id"], self.image_format)
            target = self.path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(image)
            entry = {"unit": unit, "image": relative.as_posix(), **metadata}
            self._manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._manifest.flush()
        os.fsync(self._manifest.fileno())
        self._done.write(json.dumps({"unit": unit, **stats}, ensure_ascii=False) + "\n")
        self._done.flush()
        self._completed.add(unit)

    def unit_stats(self) -> list[dict[str, Any]]:
        """Statistics of all completed units, including those of earlier (resumed) runs."""
        self._done.flush()
        text = (self.path / "completed.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines() if line]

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
        temporary = self.path / "dataset.json.tmp"
        temporary.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.path / "dataset.json")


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
