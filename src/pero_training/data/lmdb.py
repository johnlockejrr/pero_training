"""Sharded LMDB line datasets: the training storage format (decision 0001).

Layout::

    dataset.json            format version, shard list, string tables, settings and summary
    settings.json           preparation settings; a resumed run must use the same settings
    index/<column>.npy      the numeric index (see `pero_training.data.index`), one row per sample
    shards/<nnnnn>.lmdb     records (single-file LMDB environments)

Sample ``i`` is row ``i`` of the index; its record is ``r<key>`` in shard ``shard``. A record value is the
JSON metadata of `pero_training.data.records.record_metadata` (raw text, IDs, geometry, alignment)
followed by the encoded image::

    uint32 little-endian metadata length | metadata (UTF-8 JSON) | image bytes

Each unit (a page, a chunk of a line list) is written in one LMDB transaction together with its index
rows and an entry naming the unit, so a unit is either completely committed or absent: an interrupted
preparation resumes after the last committed unit without any repair. The index and ``dataset.json`` are
written when the writer is closed; a dataset without ``dataset.json`` is unfinished and cannot be read.
Finished datasets are immutable: alignments added later go into a new dataset version.

``dataset.json`` carries a **content fingerprint**: the sum (modulo 2^256) of the SHA-256 digests of all
stored record values (metadata and encoded image), so it identifies the records regardless of their order,
of the shard layout and of where the dataset is stored. Each unit entry stores the digest of its records,
which are combined when the dataset is finished; nothing is rehashed when the dataset is opened. Datasets
finished before fingerprints existed get one with :func:`add_content_fingerprint`
(``pero-training data fingerprint``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import struct
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import lmdb
import numpy as np

from pero_training.contracts import LineRecord
from pero_training.data.alignments import AlignmentSet
from pero_training.data.index import INDEX_DTYPE, LineIndex, StringTable, index_row, write_columns
from pero_training.data.records import RECORD_FORMAT_VERSION, decode_image, record_from_metadata
from pero_training.data.writing import DatasetError, PreparedRecord, prepare_output, write_json_atomic

LMDB_FORMAT = "pero-training-lmdb"
LMDB_FORMAT_VERSION = 2  # 2: margin index columns, plain crop sizes
DEFAULT_SHARD_BYTES = 4 << 30

_RECORD = b"r"
_UNIT = b"u"
_ROWS = b"i"
_TABLES = b"t"
_LENGTH = struct.Struct("<I")


def _key(prefix: bytes, number: int) -> bytes:
    return prefix + number.to_bytes(4, "big")  # big-endian keeps LMDB's key order numeric


def encode_record(metadata: dict[str, Any], image: bytes) -> bytes:
    data = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return _LENGTH.pack(len(data)) + data + image


def decode_record(value: bytes) -> tuple[dict[str, Any], bytes]:
    (length,) = _LENGTH.unpack_from(value)
    end = _LENGTH.size + length
    return json.loads(value[_LENGTH.size : end]), value[end:]


_DIGEST_MODULUS = 1 << 256


def record_digest(value: bytes) -> int:
    return int.from_bytes(hashlib.sha256(value).digest(), "big")


def fingerprint_of(digest_sum: int) -> str:
    """The content fingerprint (hex) of a sum of record digests."""
    return f"{digest_sum % _DIGEST_MODULUS:064x}"[:32]


def _shard_name(number: int) -> str:
    return f"{number:05d}.lmdb"


def _open_shard(path: Path, readonly: bool, map_size: int = 0) -> lmdb.Environment:
    if readonly:
        return lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False, meminit=False)
    return lmdb.open(str(path), subdir=False, map_size=map_size, readahead=False, meminit=False)


_READERS: dict[str, lmdb.Environment] = {}
_READERS_PID = os.getpid()


def _reader(path: str) -> lmdb.Environment:
    """The read-only environment of a shard, opened once per process: LMDB forbids opening an environment
    twice in one process and sharing it with forked children (whose inherited handles are dropped)."""
    global _READERS_PID
    if os.getpid() != _READERS_PID:
        _READERS.clear()
        _READERS_PID = os.getpid()
    env = _READERS.get(path)
    if env is None:
        env = _READERS[path] = _open_shard(Path(path), readonly=True)
    return env


def _shard_units(env: lmdb.Environment) -> Iterator[tuple[dict[str, Any], bytes]]:
    """Committed unit entries of a shard with their index rows, in commit order."""
    with env.begin() as txn:
        cursor = txn.cursor()
        if not cursor.set_range(_UNIT):
            return
        for key, value in cursor:
            if not key.startswith(_UNIT):
                break
            rows = txn.get(_ROWS + key[1:])
            if rows is None:
                raise DatasetError(f"unit entry {key!r} has no index rows; the shard is corrupted")
            yield json.loads(value), rows


class ShardedLmdbWriter:
    """Writes a sharded LMDB dataset (see the module documentation); implements ``DatasetWriter``.

    A new shard is started when the current one exceeds ``shard_bytes``; a unit is never split between
    shards. Line IDs must be unique: duplicates within a unit are rejected immediately, duplicates across
    units when the writer is closed (by sorting the line-ID hashes of the index, so that no set of IDs is
    kept in memory); a dataset with duplicates is not finished. One writer per dataset is assumed.
    """

    def __init__(
        self,
        path: str | Path,
        image_format: str = "jpg",
        resume: bool = False,
        settings: dict[str, Any] | None = None,
        shard_bytes: int = DEFAULT_SHARD_BYTES,
    ) -> None:
        self.path = Path(path)
        self.image_format = image_format
        self.shard_bytes = shard_bytes
        self.settings = prepare_output(
            self.path,
            resume,
            {
                "format_version": LMDB_FORMAT_VERSION,
                "record_format_version": RECORD_FORMAT_VERSION,
                "image_format": image_format,
                **(settings or {}),
            },
        )
        (self.path / "shards").mkdir(exist_ok=True)
        self._sources = StringTable()
        self._splits = StringTable(limit=255)
        self._completed: set[str] = set()
        self._shard = 0
        self._records = 0  # records in the current shard
        self._units = 0  # units in the current shard
        self._recover()
        self._env = self._open_current()

    def _shards(self) -> list[Path]:
        shards = sorted((self.path / "shards").glob("*.lmdb"))
        if [p.name for p in shards] != [_shard_name(n) for n in range(len(shards))]:
            raise DatasetError(f"{self.path}: shard files are not numbered consecutively")
        return shards

    def _recover(self) -> None:
        """Read the committed units of an interrupted run (transactions need no repair)."""
        for number, shard in enumerate(self._shards()):
            env = _open_shard(shard, readonly=True)
            try:
                with env.begin() as txn:
                    tables = txn.get(_TABLES)
                if tables is not None:
                    data = json.loads(tables)
                    self._sources = StringTable(data["sources"])
                    self._splits = StringTable(data["splits"], limit=255)
                self._shard, self._records, self._units = number, 0, 0
                for entry, _ in _shard_units(env):
                    if entry["unit"] in self._completed:
                        raise DatasetError(f"unit {entry['unit']!r} is committed twice; corrupted dataset")
                    self._completed.add(entry["unit"])
                    self._records = entry["first"] + entry["count"]
                    self._units += 1
            finally:
                env.close()

    def _open_current(self) -> lmdb.Environment:
        return _open_shard(
            self.path / "shards" / _shard_name(self._shard), readonly=False, map_size=2 * self.shard_bytes
        )

    def completed_units(self) -> set[str]:
        return set(self._completed)

    def write_unit(self, unit: str, records: Sequence[PreparedRecord], stats: dict[str, Any]) -> None:
        if unit in self._completed:
            raise DatasetError(f"unit {unit!r} is already committed (duplicate unit ID)")
        ids = [metadata["line_id"] for metadata, _ in records]
        if len(set(ids)) != len(ids):
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            raise DatasetError(f"unit {unit!r} contains duplicate line IDs: {duplicates[:5]}")
        if self._units and self._shard_size() >= self.shard_bytes:
            self._env.close()
            self._shard, self._records, self._units = self._shard + 1, 0, 0
            self._env = self._open_current()
        sources = StringTable(self._sources.values)
        splits = StringTable(self._splits.values, limit=255)
        rows = np.array(
            [
                index_row(metadata, self._shard, self._records + n, sources, splits)
                for n, (metadata, _) in enumerate(records)
            ],
            dtype=INDEX_DTYPE,
        )
        values = [encode_record(metadata, image) for metadata, image in records]
        digest = sum(record_digest(value) for value in values) % _DIGEST_MODULUS
        entry = {
            "unit": unit,
            "first": self._records,
            "count": len(records),
            "stats": stats,
            "digest": f"{digest:064x}",
        }
        tables = {"sources": sources.values, "splits": splits.values}
        while True:
            try:
                with self._env.begin(write=True) as txn:
                    for n, value in enumerate(values):
                        txn.put(_key(_RECORD, self._records + n), value)
                    txn.put(_key(_UNIT, self._units), json.dumps(entry, ensure_ascii=False).encode())
                    txn.put(_key(_ROWS, self._units), rows.tobytes())
                    txn.put(_TABLES, json.dumps(tables, ensure_ascii=False).encode())
                break
            except lmdb.MapFullError:  # the transaction was aborted; grow the map and retry
                self._env.set_mapsize(2 * self._env.info()["map_size"])
        self._sources, self._splits = sources, splits
        self._completed.add(unit)
        self._records += len(records)
        self._units += 1

    def _shard_size(self) -> int:
        info, stat = self._env.info(), self._env.stat()
        return int((info["last_pgno"] + 1) * stat["psize"])

    def unit_stats(self) -> Iterator[dict[str, Any]]:
        """Statistics of all committed units, including those of earlier (resumed) runs."""
        self._env.sync()
        for shard in self._shards():
            env = self._env if shard.name == _shard_name(self._shard) else _open_shard(shard, True)
            try:
                for entry, _ in _shard_units(env):
                    yield {"unit": entry["unit"], "records": entry["count"], **entry["stats"]}
            finally:
                if env is not self._env:
                    env.close()

    def close(self, info: dict[str, Any]) -> None:
        """Write the index and ``dataset.json``; raises :class:`DatasetError` on duplicate line IDs."""
        self._env.close()
        shards = self._shards()
        if shards and self._units == 0 and self._shard > 0:  # an empty last shard (rotation, then crash)
            empty = shards.pop()
            empty.unlink()
            Path(f"{empty}-lock").unlink(missing_ok=True)
        counts = []
        digest_sum = 0
        for shard in shards:
            env = _open_shard(shard, readonly=True)
            try:
                entries = [entry for entry, _ in _shard_units(env)]
                counts.append(sum(entry["count"] for entry in entries))
                for entry in entries:
                    if "digest" in entry:
                        digest_sum += int(entry["digest"], 16)
                    else:  # committed by a writer version without unit digests
                        digest_sum += _range_digest(env, entry["first"], entry["count"])
            finally:
                env.close()
        length = sum(counts)

        def parts() -> Iterator[np.ndarray]:
            for shard in shards:
                env = _open_shard(shard, readonly=True)
                try:
                    for _, rows in _shard_units(env):
                        yield np.frombuffer(rows, dtype=INDEX_DTYPE)
                finally:
                    env.close()

        temporary = self.path / "index.tmp"
        shutil.rmtree(temporary, ignore_errors=True)
        write_columns(temporary, None, length, parts())
        index = LineIndex(temporary, length)
        _check_unique_ids(index, shards)
        del index
        shutil.rmtree(self.path / "index", ignore_errors=True)
        os.replace(temporary, self.path / "index")
        for shard in shards:
            Path(f"{shard}-lock").unlink(missing_ok=True)
        meta = {
            "format": LMDB_FORMAT,
            "format_version": LMDB_FORMAT_VERSION,
            "record_format_version": RECORD_FORMAT_VERSION,
            "length": length,
            "image_format": self.image_format,
            "shards": [
                {"file": f"shards/{s.name}", "records": c, "bytes": s.stat().st_size}
                for s, c in zip(shards, counts, strict=True)
            ],
            "sources": self._sources.values,
            "splits": self._splits.values,
            "content_fingerprint": fingerprint_of(digest_sum),
            "settings": self.settings,
            **info,
        }
        write_json_atomic(self.path / "dataset.json", meta)


def _range_digest(env: lmdb.Environment, first: int, count: int) -> int:
    with env.begin() as txn:
        total = 0
        for key in range(first, first + count):
            value = txn.get(_key(_RECORD, key))
            if value is None:
                raise DatasetError(f"record {key} is missing")
            total += record_digest(value)
        return total


def compute_content_fingerprint(path: str | Path) -> str:
    """The content fingerprint of a finished dataset, computed by reading every record value once."""
    dataset = LineDataset(path)
    total = 0
    for shard in range(len(dataset._shards)):
        with dataset._env(shard).begin() as txn:
            cursor = txn.cursor()
            if not cursor.set_range(_RECORD):
                continue
            for key, value in cursor:
                if not key.startswith(_RECORD):
                    break
                total += record_digest(value)
    dataset.close()
    return fingerprint_of(total)


def add_content_fingerprint(path: str | Path) -> str:
    """Compute the content fingerprint of a dataset finished without one and store it in
    ``dataset.json``. A dataset that already has a fingerprint is verified instead (DatasetError if the
    records no longer match it)."""
    meta_path = Path(path) / "dataset.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fingerprint = compute_content_fingerprint(path)
    stored = meta.get("content_fingerprint")
    if stored is not None:
        if stored != fingerprint:
            raise DatasetError(f"{path}: the records do not match the stored content fingerprint")
        return fingerprint
    meta["content_fingerprint"] = fingerprint
    write_json_atomic(meta_path, meta)
    return fingerprint


def _check_unique_ids(index: LineIndex, shards: list[Path]) -> None:
    hashes = index["line_hash"]
    order = np.argsort(hashes, kind="stable")
    sorted_hashes = hashes[order]
    equal = np.flatnonzero(sorted_hashes[1:] == sorted_hashes[:-1])
    if len(equal) == 0:
        return
    samples = np.unique(np.concatenate([order[equal], order[equal + 1]]))
    envs: dict[int, lmdb.Environment] = {}
    try:
        seen: dict[str, int] = {}
        duplicates: list[str] = []
        for sample in samples:
            shard, key = int(index["shard"][sample]), int(index["key"][sample])
            env = envs.get(shard) or envs.setdefault(shard, _open_shard(shards[shard], readonly=True))
            with env.begin() as txn:
                value = txn.get(_key(_RECORD, key))
            if value is None:
                raise DatasetError(f"record {key} of shard {shard} is missing; corrupted dataset")
            metadata, _ = decode_record(value)
            line_id = metadata["line_id"]
            if line_id in seen:
                duplicates.append(line_id)
            seen[line_id] = int(sample)
    finally:
        for env in envs.values():
            env.close()
    if duplicates:
        raise DatasetError(
            f"{len(duplicates)} duplicate line IDs (e.g. {sorted(set(duplicates))[:5]}); "
            "the dataset is not finished"
        )


class LineDataset:
    """A finished sharded LMDB dataset: ``len()``, ``dataset[i]`` → :class:`LineRecord`.

    With ``alignments``, an alignment set of the dataset (`pero_training.data.alignments`) replaces the
    alignments of its samples in records and in the index; opening then also reads the ``line_hash``
    index column once, to check that the set belongs to this dataset in this order.

    Opening reads only ``dataset.json``; index columns are memory-mapped on first use and shards are
    opened lazily, once per process (so a dataset object can be pickled and handed to DataLoader workers).
    Nothing is read or decoded at startup and no per-record Python objects are kept.
    """

    def __init__(self, path: str | Path, alignments: str | Path | None = None) -> None:
        self.path = Path(path)
        meta_path = self.path / "dataset.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{self.path} is not a finished LMDB dataset (no dataset.json)")
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta.get("format") != LMDB_FORMAT:
            raise ValueError(f"{self.path} is not an LMDB dataset (format {self.meta.get('format')!r})")
        versions = (self.meta.get("format_version"), self.meta.get("record_format_version"))
        if versions != (LMDB_FORMAT_VERSION, RECORD_FORMAT_VERSION):
            raise ValueError(
                f"{self.path}: unsupported LMDB dataset version {versions[0]!r} (records {versions[1]!r}); "
                f"supported: {LMDB_FORMAT_VERSION} (records {RECORD_FORMAT_VERSION}); prepare it again"
            )
        self.content_fingerprint: str | None = self.meta.get("content_fingerprint")
        self.alignments: AlignmentSet | None = None
        self.index = LineIndex(self.path / "index", int(self.meta["length"]))
        if alignments is not None:  # checks the dataset's identity and order (reads one index column)
            self.alignments = AlignmentSet(alignments)
            self.alignments.check_dataset(self.content_fingerprint, len(self.index), self.index)
            self.index = LineIndex(self.path / "index", len(self.index), self.alignments.columns)
        self.sources: list[str | None] = self.meta["sources"]
        self.splits: list[str | None] = self.meta["splits"]
        self._shards = [str((self.path / s["file"]).resolve()) for s in self.meta["shards"]]

    def __len__(self) -> int:
        return len(self.index)

    def _env(self, shard: int) -> lmdb.Environment:
        return _reader(self._shards[shard])

    def raw(self, sample: int) -> tuple[dict[str, Any], bytes]:
        """Metadata and encoded image of a sample, without decoding the image."""
        if not 0 <= sample < len(self):
            raise IndexError(f"sample {sample} out of range [0, {len(self)})")
        shard, key = int(self.index["shard"][sample]), int(self.index["key"][sample])
        with self._env(shard).begin() as txn:
            value = txn.get(_key(_RECORD, key))
        if value is None:
            raise DatasetError(f"{self.path}: record {key} of shard {shard} is missing")
        metadata, image = decode_record(value)
        if self.alignments is not None:
            entry = self.alignments.entry(sample)
            if entry is not None:
                if entry["line_id"] != metadata["line_id"]:
                    raise DatasetError(
                        f"{self.alignments.path}: sample {sample} is line {entry['line_id']!r} in the "
                        f"alignment set but {metadata['line_id']!r} in the dataset"
                    )
                metadata["alignment"] = entry["alignment"]
        return metadata, image

    def metadata(self, sample: int) -> dict[str, Any]:
        return self.raw(sample)[0]

    def __getitem__(self, sample: int) -> LineRecord:
        metadata, image = self.raw(sample)
        return record_from_metadata(metadata, decode_image(image))

    def __getitems__(self, samples: Sequence[int]) -> list[LineRecord]:
        return [self[int(sample)] for sample in samples]

    def record_keys(self, shard: int) -> np.ndarray:
        """Sorted keys of all records stored in a shard (read from LMDB keys only, not values)."""
        with self._env(shard).begin() as txn:
            cursor = txn.cursor()
            if not cursor.set_range(_RECORD):
                return np.zeros(0, dtype=np.int64)
            keys = itertools.takewhile(
                lambda key: key.startswith(_RECORD), cursor.iternext(keys=True, values=False)
            )
            return np.fromiter((int.from_bytes(key[1:], "big") for key in keys), dtype=np.int64)

    def find(self, line_id: str) -> int | None:
        """Sample ID of a line ID, or None."""
        for sample in self.index.find(line_id):
            if self.metadata(int(sample))["line_id"] == line_id:
                return int(sample)
        return None

    def close(self) -> None:
        """Close the shard handles of this dataset in this process (they reopen on the next read)."""
        paths = [*self._shards, *([self.alignments._lmdb] if self.alignments is not None else [])]
        for path in paths:
            env = _READERS.pop(path, None)
            if env is not None:
                env.close()


def write_units(
    units: Iterable[tuple[str, list[PreparedRecord], dict[str, Any]]], writer: ShardedLmdbWriter
) -> int:
    """Write ``(unit, records, stats)`` items not yet committed (e.g. from
    `pero_training.data.directory.read_directory_units`); returns the number of units written."""
    completed = writer.completed_units()
    written = 0
    for unit, records, stats in units:
        if unit not in completed:
            writer.write_unit(unit, records, stats)
            written += 1
    return written
