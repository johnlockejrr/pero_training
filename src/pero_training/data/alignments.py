"""Alignment sets: alignments of a finished LMDB dataset stored next to it, without copying its records.

A finished dataset is immutable, and copying its images to add alignments would double its size, so
offline alignments (``pero-training data align``, docs/alignment.md) go into a separate directory::

    alignments.json         format, the dataset's content fingerprint and length, provenance, settings,
                            summary; written last (a set without it is unfinished)
    settings.json           the settings of the run; a resumed run must use the same
    alignments.lmdb         one entry per aligned sample, and the committed chunks
    index/flags.npy         the dataset's ``flags`` column with the alignment flags of the set
    index/alignment.npy     the dataset's ``alignment`` column (source) with those of the set

An entry ``a<sample>`` holds ``{"line_id", "alignment", "report"}``: the serialized alignment
(`pero_training.data.records.alignment_to_dict`) and the aligner's diagnostics. Samples are aligned in
chunks; each chunk is committed in one transaction together with an entry naming it and its index
values, so an interrupted run resumes after the last committed chunk.

``LineDataset(path, alignments=set_path)`` reads the dataset with the set: records of samples in the set
carry the set's alignment instead of their own, and the index has the set's ``flags`` and ``alignment``
columns (`select_samples(..., require=IndexFlags.ALIGNED_SPANS)` then selects aligned lines).

Entries and index columns are keyed by sample position, so a set belongs to one dataset **in one
order**: it records the dataset's content fingerprint (which records), its length and its order digest
(:func:`order_digest`: which line is at which position). Opening a dataset with a set and resuming a
run both check all three, so neither the index overlay nor a resumed run can attach to a dataset with
the same records in another order. Every entry also names the line ID of its sample, checked when it is
read.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import lmdb
import numpy as np

from pero_training.data.index import ALIGNMENT_FLAGS, alignment_columns
from pero_training.data.writing import DatasetError, prepare_output, write_json_atomic

ALIGNMENTS_FORMAT = "pero-training-alignments"
ALIGNMENTS_FORMAT_VERSION = 1
META_FILE = "alignments.json"
LMDB_FILE = "alignments.lmdb"
COLUMNS = ("flags", "alignment")

_ENTRY = b"a"
_CHUNK = b"c"
_ROWS = b"r"
_ROW = np.dtype([("sample", "<u4"), ("flags", "u1"), ("alignment", "u1")])
_KEY = struct.Struct(">I")  # big-endian keeps LMDB's key order numeric


def _key(prefix: bytes, number: int) -> bytes:
    return prefix + _KEY.pack(number)


def order_digest(index: Any) -> str:
    """Digest (hex, 32 characters) of a dataset's line-ID hashes in sample order: identifies which line
    is at which position. Reads the ``line_hash`` index column (8 bytes per line) once."""
    digest = hashlib.sha256()
    column = index["line_hash"]
    for start in range(0, len(column), 1 << 20):
        digest.update(np.ascontiguousarray(column[start : start + (1 << 20)]).tobytes())
    return digest.hexdigest()[:32]


class AlignmentWriter:
    """Writes an alignment set for ``dataset`` (a `pero_training.data.lmdb.LineDataset`) into ``path``.

    ``settings`` (provenance, aligner settings, the selection and chunking) are stored in
    ``settings.json``; resuming needs the same settings and the same dataset. One writer per set.
    """

    def __init__(
        self, path: str | Path, dataset: Any, settings: dict[str, Any], resume: bool = False
    ) -> None:
        self.path = Path(path)
        self.dataset = dataset
        fingerprint = dataset.content_fingerprint
        if fingerprint is None:
            raise DatasetError(
                f"{dataset.path} has no content fingerprint; add it with `pero-training data fingerprint`"
            )
        self.settings = prepare_output(
            self.path,
            resume,
            {
                "format_version": ALIGNMENTS_FORMAT_VERSION,
                "dataset_fingerprint": fingerprint,
                "dataset_length": len(dataset),
                "dataset_order": order_digest(dataset.index),
                **settings,
            },
            finished=META_FILE,
        )
        self._env = lmdb.open(
            str(self.path / LMDB_FILE), subdir=False, map_size=1 << 30, readahead=False, meminit=False
        )

    def completed_chunks(self) -> set[int]:
        return {int(entry["chunk"]) for entry, _ in self._chunks()}

    def _chunks(self) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
        with self._env.begin() as txn:
            cursor = txn.cursor()
            if not cursor.set_range(_CHUNK):
                return
            for key, value in cursor:
                if not key.startswith(_CHUNK):
                    break
                rows = txn.get(_ROWS + key[1:])
                if rows is None:
                    raise DatasetError(f"chunk entry {key!r} has no index rows; the set is corrupted")
                yield json.loads(value), np.frombuffer(rows, dtype=_ROW)

    def write_chunk(
        self, chunk: int, entries: Sequence[tuple[int, dict[str, Any]]], stats: dict[str, Any]
    ) -> None:
        """Commit ``(sample, entry)`` pairs (entry: ``{"line_id", "alignment", "report"}``) as chunk
        ``chunk``."""
        if chunk in self.completed_chunks():
            raise DatasetError(f"chunk {chunk} is already committed")
        rows = np.zeros(len(entries), dtype=_ROW)
        values = []
        for row, (sample, entry) in enumerate(entries):
            if not 0 <= sample < len(self.dataset):
                raise DatasetError(f"sample {sample} outside the dataset")
            flags, code = alignment_columns(entry["alignment"])
            rows[row] = (sample, int(flags), code)
            values.append((_key(_ENTRY, sample), json.dumps(entry, ensure_ascii=False).encode()))
        info = json.dumps({"chunk": chunk, "count": len(entries), "stats": stats}).encode()
        while True:
            try:
                with self._env.begin(write=True) as txn:
                    for key, value in values:
                        txn.put(key, value)
                    txn.put(_key(_CHUNK, chunk), info)
                    txn.put(_key(_ROWS, chunk), rows.tobytes())
                break
            except lmdb.MapFullError:  # the transaction was aborted; grow the map and retry
                self._env.set_mapsize(2 * self._env.info()["map_size"])

    def chunk_stats(self) -> Iterator[dict[str, Any]]:
        for entry, _ in self._chunks():
            yield {"chunk": entry["chunk"], "count": entry["count"], **entry["stats"]}

    def close(self, info: dict[str, Any]) -> None:
        """Write the index columns and ``alignments.json``."""
        index = self.dataset.index
        flags = np.array(index["flags"], dtype=np.uint8)
        codes = np.array(index["alignment"], dtype=np.uint8)
        aligned = 0
        for _, rows in self._chunks():
            samples = rows["sample"].astype(np.int64)
            flags[samples] = (flags[samples] & ~np.uint8(int(ALIGNMENT_FLAGS))) | rows["flags"]
            codes[samples] = rows["alignment"]
            aligned += len(rows)
        self._env.sync()
        self._env.close()
        (self.path / "index").mkdir(exist_ok=True)
        for name, column in (("flags", flags), ("alignment", codes)):
            np.save(self.path / "index" / f"{name}.npy", column)
        Path(f"{self.path / LMDB_FILE}-lock").unlink(missing_ok=True)
        write_json_atomic(
            self.path / META_FILE,
            {
                "format": ALIGNMENTS_FORMAT,
                "format_version": ALIGNMENTS_FORMAT_VERSION,
                "dataset_fingerprint": self.settings["dataset_fingerprint"],
                "dataset_length": self.settings["dataset_length"],
                "dataset_order": self.settings["dataset_order"],
                "entries": aligned,
                "settings": self.settings,
                **info,
            },
        )


class AlignmentSet:
    """A finished alignment set (read-only; opened lazily, once per process, like dataset shards)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        meta_path = self.path / META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(f"{self.path} is not a finished alignment set (no {META_FILE})")
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta.get("format") != ALIGNMENTS_FORMAT:
            raise ValueError(f"{self.path} is not an alignment set (format {self.meta.get('format')!r})")
        if self.meta.get("format_version") != ALIGNMENTS_FORMAT_VERSION:
            raise ValueError(
                f"{self.path}: unsupported alignment set version {self.meta.get('format_version')!r}"
            )
        self._lmdb = str((self.path / LMDB_FILE).resolve())

    def fingerprint(self) -> str:
        """Identifies the set's content, not its path: its metadata (settings, provenance, number of entries)
        and its index columns. Aligning a dataset again, also in place, changes it."""
        digest = hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode())
        for column in sorted(COLUMNS):
            digest.update((self.path / "index" / f"{column}.npy").read_bytes())
        return digest.hexdigest()[:16]

    @property
    def columns(self) -> dict[str, Path]:
        """Index columns of the set (for `pero_training.data.index.LineIndex` overrides)."""
        return {column: self.path / "index" for column in COLUMNS}

    def check_dataset(self, fingerprint: str | None, length: int, index: Any) -> None:
        """Raise ValueError unless the set belongs to the dataset with this content fingerprint, length
        and index (its order digest)."""
        expected = (self.meta["dataset_fingerprint"], self.meta["dataset_length"])
        if (fingerprint, length) != expected:
            raise ValueError(
                f"{self.path} belongs to another dataset (content fingerprint {expected[0]}, "
                f"{expected[1]} lines; this one: {fingerprint}, {length} lines)"
            )
        if order_digest(index) != self.meta["dataset_order"]:
            raise ValueError(
                f"{self.path} belongs to a dataset with the same records in another order; "
                "align this dataset again"
            )

    def entry(self, sample: int) -> dict[str, Any] | None:
        """The stored entry of a sample, or None if the set has none for it."""
        from pero_training.data.lmdb import _reader

        with _reader(self._lmdb).begin() as txn:
            value = txn.get(_key(_ENTRY, sample))
        return None if value is None else dict(json.loads(value))

    def entries(self) -> Iterator[tuple[int, dict[str, Any]]]:
        """All ``(sample, entry)`` pairs in sample order."""
        from pero_training.data.lmdb import _reader

        with _reader(self._lmdb).begin() as txn:
            cursor = txn.cursor()
            if not cursor.set_range(_ENTRY):
                return
            for key, value in cursor:
                if not key.startswith(_ENTRY):
                    break
                yield _KEY.unpack(key[1:])[0], json.loads(value)
