"""Compact numeric index of a line dataset, stored column-wise as memory-mapped ``.npy`` files.

The index lets samplers select and batch lines without reading records or keeping strings in memory.
Row ``i`` describes sample ``i`` (the dataset's stable sample ID); records are read from the shards only
when a batch is loaded. Strings appear only as small tables (sources, splits) or as 64-bit hashes
(documents, pages, regions, line IDs), which is enough for grouping and lookup.

Columns (all little-endian):

==================  ========  ==========================================================================
``shard``           uint16    shard holding the record
``key``             uint32    record number within the shard
``width``           uint32    plain crop width in pixels (without margins)
``height``          uint16    plain crop height in pixels (without margins)
``margin_rows``     uint16    stored rows above and below the plain crop
``margin_columns``  uint16    stored columns at both ends of the plain crop
``text_length``     uint32    length of the raw transcription in code points
``nfc_length``      uint32    length of the NFC-normalized transcription in code points
``source``          uint16    index into the dataset's ``sources`` table (which may contain null)
``split``           uint8     index into the dataset's ``splits`` table (which may contain null)
``document``        uint64    hash of the document ID (0 = none)
``page``            uint64    hash of the page ID (0 = none)
``page_number``     int32     position of the page in its document (-1 = none)
``region``          uint64    hash of the (page ID, region ID) pair (0 = none)
``reading_order``   int32     index of the line in its page's reading order (-1 = none)
``flags``           uint8     :class:`IndexFlags`
``alignment``       uint8     alignment source: 0 = none, else 1 + position in ``ALIGNMENT_SOURCES``
``line_hash``       uint64    hash of the line ID (lookup and duplicate detection)
==================  ========  ==========================================================================

Records of a page are stored consecutively in reading order, so runs of equal ``page`` give the
contiguous lines of a page and runs of equal ``region`` the contiguous lines of a text region (see
:func:`runs`). Pages of a document are ordered by ``page_number``; they need not be stored consecutively.
"""

from __future__ import annotations

import enum
import hashlib
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from pero_training.contracts import AlignmentSource, AlignmentStatus

INDEX_DTYPE = np.dtype(
    [
        ("shard", "<u2"),
        ("key", "<u4"),
        ("width", "<u4"),
        ("height", "<u2"),
        ("margin_rows", "<u2"),
        ("margin_columns", "<u2"),
        ("text_length", "<u4"),
        ("nfc_length", "<u4"),
        ("source", "<u2"),
        ("split", "u1"),
        ("document", "<u8"),
        ("page", "<u8"),
        ("page_number", "<i4"),
        ("region", "<u8"),
        ("reading_order", "<i4"),
        ("flags", "u1"),
        ("alignment", "u1"),
        ("line_hash", "<u8"),
    ]
)
COLUMNS: tuple[str, ...] = tuple(INDEX_DTYPE.names or ())
ALIGNMENT_SOURCES: tuple[AlignmentSource, ...] = tuple(AlignmentSource)


class IndexFlags(enum.IntFlag):
    GEOMETRY = 1  # the record has page geometry (crop transform)
    ALIGNMENT = 2  # an alignment was attempted (any status)
    ALIGNED_SPANS = 4  # the alignment has usable spans (status aligned or partial)
    FULLY_ALIGNED = 8  # spans cover the whole text (status aligned)


def string_hash(value: str | None) -> int:
    """Stable 64-bit hash of a string; 0 is reserved for None."""
    if value is None:
        return 0
    digest = int.from_bytes(hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "little")
    return digest or 1


def region_hash(page_id: str | None, region_id: str | None) -> int:
    """Hash of a region; region IDs are unique only within a page, so the page ID is part of the key."""
    return 0 if region_id is None else string_hash(f"{page_id or ''}\n{region_id}")


class StringTable:
    """Append-only table of strings (or None) with numeric IDs, for low-cardinality fields."""

    def __init__(self, values: list[str | None] | None = None, limit: int = 2**16) -> None:
        self.values: list[str | None] = list(values or [])
        self._ids = {value: number for number, value in enumerate(self.values)}
        self.limit = limit

    def id(self, value: str | None) -> int:
        number = self._ids.get(value)
        if number is None:
            if len(self.values) >= self.limit:
                raise ValueError(f"more than {self.limit} distinct values")
            number = self._ids[value] = len(self.values)
            self.values.append(value)
        return number


ALIGNMENT_FLAGS = IndexFlags.ALIGNMENT | IndexFlags.ALIGNED_SPANS | IndexFlags.FULLY_ALIGNED


def alignment_columns(alignment: Mapping[str, Any] | None) -> tuple[IndexFlags, int]:
    """The alignment flags and the ``alignment`` column value of a serialized alignment (or None)."""
    flags = IndexFlags(0)
    if alignment is None:
        return flags, 0
    flags |= IndexFlags.ALIGNMENT
    status = AlignmentStatus(alignment["status"])
    if status is not AlignmentStatus.FAILED:
        flags |= IndexFlags.ALIGNED_SPANS
    if status is AlignmentStatus.ALIGNED:
        flags |= IndexFlags.FULLY_ALIGNED
    return flags, 1 + ALIGNMENT_SOURCES.index(AlignmentSource(alignment["source"]))


def index_row(
    metadata: Mapping[str, Any], shard: int, key: int, sources: StringTable, splits: StringTable
) -> tuple[Any, ...]:
    """The index row of a record, given its metadata (see `pero_training.data.records.record_metadata`)."""
    flags, alignment_code = alignment_columns(metadata.get("alignment"))
    if metadata.get("geometry") is not None:
        flags |= IndexFlags.GEOMETRY
    reading_order = metadata.get("reading_order")
    page_number = metadata.get("page_number")
    region = metadata.get("region_id")
    margin_rows, margin_columns = metadata.get("margins", (0, 0))
    return (
        shard,
        key,
        metadata["width"] - 2 * margin_columns,
        metadata["height"] - 2 * margin_rows,
        margin_rows,
        margin_columns,
        len(metadata["text"]),
        len(unicodedata.normalize("NFC", metadata["text"])),  # NFC may lengthen text (U+0344 → 2)
        sources.id(metadata.get("source")),
        splits.id(metadata.get("split")),
        string_hash(metadata.get("document_id")),
        string_hash(metadata.get("page_id")),
        -1 if page_number is None else page_number,
        region_hash(metadata.get("page_id"), region),
        -1 if reading_order is None else reading_order,
        int(flags),
        alignment_code,
        string_hash(metadata["line_id"]),
    )


class LineIndex:
    """Read-only, memory-mapped columns of a dataset index. Columns are mapped on first access; mapped
    pages are shared between processes through the page cache, so workers add little memory."""

    def __init__(self, path: str | Path, length: int, overrides: Mapping[str, Path] | None = None) -> None:
        self.path = Path(path)
        self.length = length
        #: Columns read from other directories (an alignment set's ``flags`` and ``alignment``).
        self.overrides = dict(overrides or {})
        self._columns: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, column: str) -> np.ndarray:
        if column not in INDEX_DTYPE.names:  # type: ignore[operator]
            raise KeyError(f"unknown index column {column!r}")
        array = self._columns.get(column)
        if array is None:
            array = np.load(self.overrides.get(column, self.path) / f"{column}.npy", mmap_mode="r")
            if array.shape != (self.length,) or array.dtype != INDEX_DTYPE[column]:
                raise ValueError(f"index column {column} has shape {array.shape} and type {array.dtype}")
            self._columns[column] = array
        return array

    def __getstate__(self) -> dict[str, Any]:
        return {"path": self.path, "length": self.length, "overrides": self.overrides, "_columns": {}}

    def row(self, sample: int) -> dict[str, int]:
        return {column: int(self[column][sample]) for column in COLUMNS}

    def has_flags(self, flags: IndexFlags) -> np.ndarray:
        """Bool mask of samples having all ``flags``."""
        return np.asarray((self["flags"] & int(flags)) == int(flags))

    def find(self, line_id: str) -> np.ndarray:
        """Candidate samples of a line ID (by hash; normally zero or one). Scans one column."""
        return np.asarray(np.flatnonzero(self["line_hash"] == string_hash(line_id)))


def runs(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(starts, ends)`` of maximal runs of equal consecutive values, e.g. of ``index["page"]``: the
    lines of a page in reading order are ``range(start, end)``."""
    if len(values) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    change = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.concatenate([[0], change]).astype(np.int64)
    ends = np.concatenate([change, [len(values)]]).astype(np.int64)
    return starts, ends


def write_columns(path: Path, rows: np.ndarray | None, length: int, parts: Any = None) -> None:
    """Write index columns of ``length`` rows to ``path``: from ``rows`` (a structured array with
    ``INDEX_DTYPE``) or streamed from ``parts``, an iterable of such arrays."""
    path.mkdir(parents=True, exist_ok=True)
    outputs = {
        column: np.lib.format.open_memmap(
            path / f"{column}.npy", mode="w+", dtype=INDEX_DTYPE[column], shape=(length,)
        )
        for column in COLUMNS
    }
    position = 0
    for part in [rows] if rows is not None else parts:
        for column in COLUMNS:
            outputs[column][position : position + len(part)] = part[column]
        position += len(part)
    if position != length:
        raise ValueError(f"index has {position} rows, expected {length}")
    for array in outputs.values():
        array.flush()
