"""Statistics, validation and loading benchmarks of sharded LMDB datasets."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from pero_training.contracts import ContractError
from pero_training.data.batching import (
    BatchLimits,
    DynamicBatchSampler,
    LineCollator,
    input_widths,
    line_loader,
)
from pero_training.data.index import ALIGNMENT_SOURCES, COLUMNS, IndexFlags, StringTable, index_row
from pero_training.data.lmdb import LineDataset
from pero_training.data.records import decode_image, record_from_metadata
from pero_training.data.sampling import TrainingSampler, select_samples

_QUANTILES = (0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0)


def _distribution(values: np.ndarray) -> dict[str, float]:
    if len(values) == 0:
        return {}
    quantiles = np.quantile(values, _QUANTILES)
    summary = {f"p{round(q * 100)}": float(v) for q, v in zip(_QUANTILES, quantiles, strict=True)}
    return {"mean": round(float(values.mean()), 2), **summary}


def dataset_stats(dataset: LineDataset, line_height: int = 48) -> dict[str, Any]:
    """Statistics computed from the index only (no records are read)."""
    index = dataset.index
    flags = index["flags"]
    alignment = index["alignment"]
    sources = np.bincount(index["source"], minlength=len(dataset.sources))
    splits = np.bincount(index["split"], minlength=len(dataset.splits))
    alignment_sources = {
        ("none" if code == 0 else str(ALIGNMENT_SOURCES[code - 1])): int(count)
        for code, count in enumerate(np.bincount(alignment, minlength=1 + len(ALIGNMENT_SOURCES)))
        if count
    }
    return {
        "lines": len(dataset),
        "shards": len(dataset.meta["shards"]),
        "bytes": sum(s["bytes"] for s in dataset.meta["shards"]),
        "sources": {str(name): int(count) for name, count in zip(dataset.sources, sources, strict=True)},
        "splits": {str(name): int(count) for name, count in zip(dataset.splits, splits, strict=True)},
        "documents": len(np.unique(index["document"])),
        "pages": len(np.unique(index["page"])),
        "regions": len(np.unique(index["region"])),
        "height": _distribution(index["height"]),
        "width": _distribution(index["width"]),
        f"input_width_at_{line_height}px": _distribution(
            input_widths(index["width"], index["height"], line_height)
        ),
        "text_length": _distribution(index["text_length"]),
        "empty_text": int(np.count_nonzero(index["text_length"] == 0)),
        "with_geometry": int(np.count_nonzero(flags & IndexFlags.GEOMETRY)),
        "alignment": {
            "attempted": int(np.count_nonzero(flags & IndexFlags.ALIGNMENT)),
            "with_spans": int(np.count_nonzero(flags & IndexFlags.ALIGNED_SPANS)),
            "fully_aligned": int(np.count_nonzero(flags & IndexFlags.FULLY_ALIGNED)),
            "sources": alignment_sources,
        },
    }


def _check_coverage(dataset: LineDataset, report: Callable[[int, str], None]) -> None:
    """Every stored record is referenced by exactly one index row, and every row by a stored record."""
    shards, keys = dataset.index["shard"], dataset.index["key"]
    order = np.lexsort((keys, shards))
    sorted_shards, sorted_keys = shards[order], keys[order]
    same = np.flatnonzero((sorted_shards[1:] == sorted_shards[:-1]) & (sorted_keys[1:] == sorted_keys[:-1]))
    for position in same:
        sample, other = int(order[position + 1]), int(order[position])
        report(
            sample,
            f"references the same record as sample {other} (shard {shards[sample]}, key {keys[sample]})",
        )
    starts = np.searchsorted(sorted_shards, np.arange(len(dataset.meta["shards"]) + 1))
    if starts[-1] != len(order):
        sample = int(order[starts[-1]])
        report(sample, f"references shard {shards[sample]}, which does not exist")
    for shard, info in enumerate(dataset.meta["shards"]):
        stored = dataset.record_keys(shard)
        referenced = np.unique(sorted_keys[starts[shard] : starts[shard + 1]])
        if len(stored) != info["records"]:
            report(-1, f"shard {shard} stores {len(stored)} records, dataset.json says {info['records']}")
        for key in np.setdiff1d(stored, referenced)[:20]:
            report(-1, f"record {key} of shard {shard} is not referenced by any index row (missing sample)")
        unreferenced = len(np.setdiff1d(stored, referenced))
        if unreferenced > 20:
            report(-1, f"... {unreferenced - 20} more unreferenced records in shard {shard}")
        for key in np.setdiff1d(referenced, stored)[:20]:
            sample = int(np.flatnonzero((shards == shard) & (keys == key))[0])
            report(sample, f"references record {key} of shard {shard}, which is not stored")


def validate_dataset(
    dataset: LineDataset,
    max_messages: int = 100,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Check that the index references every stored record exactly once, then read every record: decode
    it, check it against the contracts and compare it with its index row. Returns the number of index
    rows, the number of problems and the first messages."""
    sources = StringTable(list(dataset.sources))
    splits = StringTable(list(dataset.splits), limit=255)
    problems = 0
    messages: list[str] = []

    def report(sample: int, message: str) -> None:
        nonlocal problems
        problems += 1
        if len(messages) < max_messages:
            messages.append(f"sample {sample}: {message}")

    _check_coverage(dataset, report)
    order = np.lexsort((dataset.index["key"], dataset.index["shard"]))  # read shards sequentially
    for count, sample in enumerate(order, start=1):
        sample = int(sample)
        try:
            metadata, image = dataset.raw(sample)
            record = record_from_metadata(metadata, decode_image(image))
            if record.geometry is not None and record.geometry.transform:
                transform = record.geometry.transform  # absent margins mean 0, as in from_params
                margins = (transform.get("margin_rows", 0), transform.get("margin_columns", 0))
                if margins != record.margins:
                    report(sample, f"margins {record.margins} differ from the crop transform's {margins}")
            stored = dataset.index.row(sample)
            expected = dict(
                zip(
                    COLUMNS, index_row(metadata, stored["shard"], stored["key"], sources, splits), strict=True
                )
            )
            differing = [c for c in COLUMNS if int(expected[c]) != stored[c]]
            if differing:
                report(sample, f"index differs from the record in {differing}")
        except (ValueError, KeyError, ContractError) as error:
            report(sample, f"{type(error).__name__}: {error}")
        if progress is not None and count % 10000 == 0:
            progress(count)
    if len(sources.values) != len(dataset.sources) or len(splits.values) != len(dataset.splits):
        report(-1, "records name sources or splits missing from the dataset tables")
    return {"records": len(dataset), "problems": problems, "messages": messages}


def process_memory_mb(pid: int) -> dict[str, float]:
    """Resident (RSS), proportional (PSS: shared pages split between their users), private (USS) and
    anonymous memory of a process in MiB, from Linux ``/proc``; empty where unavailable. RSS, PSS and USS
    include mapped file pages (LMDB shards, index columns), which are reclaimable page cache; anonymous
    memory (heap, arrays, tensors) is what the process itself allocated."""
    try:
        with open(f"/proc/{pid}/smaps_rollup", encoding="ascii") as rollup:
            fields = {
                k: int(v.split()[0])
                for k, v in (line.split(":", 1) for line in rollup if ":" in line[:30])
                if v.split() and v.split()[0].isdigit()
            }
    except OSError:
        return {}
    private = fields.get("Private_Clean", 0) + fields.get("Private_Dirty", 0)
    return {
        "rss": round(fields.get("Rss", 0) / 1024, 1),
        "pss": round(fields.get("Pss", 0) / 1024, 1),
        "uss": round(private / 1024, 1),
        "anonymous": round(fields.get("Anonymous", 0) / 1024, 1),
    }


def _children(pid: int) -> list[int]:
    children: list[int] = []
    for task in Path(f"/proc/{pid}/task").glob("*"):
        with contextlib.suppress(OSError):
            children.extend(int(c) for c in (task / "children").read_text().split())
    return children


def evict_from_page_cache(path: str | Path) -> int:
    """Ask the kernel to drop cached pages of a dataset's files (shards and index), so that the next reads
    come from storage. Works without privileges for files no process has dirty pages in; returns bytes
    advised. Not available on all platforms (then nothing happens)."""
    advised = 0
    root = Path(path)
    for file in [*root.glob("shards/*.lmdb"), *root.glob("index/*.npy")]:
        if not hasattr(os, "posix_fadvise"):
            break
        descriptor = os.open(file, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
            advised += file.stat().st_size
        finally:
            os.close(descriptor)
    return advised


def benchmark_loading(
    path: str,
    limits: BatchLimits,
    batches: int = 200,
    workers: int = 0,
    splits: list[str] | None = None,
    seed: int = 0,
    cold: bool = False,
) -> dict[str, Any]:
    """Measure startup latency, loading throughput and padding of training batches read from ``path``.
    With ``cold``, the dataset's files are evicted from the page cache first."""
    evicted = evict_from_page_cache(path) if cold else 0
    baseline = process_memory_mb(os.getpid())
    started = time.perf_counter()
    dataset = LineDataset(path)
    opened = time.perf_counter()
    samples = select_samples(dataset.index, dataset.sources, dataset.splits, splits=splits)
    samples = samples[limits.fits_alone(dataset.index, samples)]
    sampler = DynamicBatchSampler(dataset.index, TrainingSampler(samples, seed=seed), limits, seed=seed)
    first_ids = next(iter(sampler))
    selected = time.perf_counter()
    loader = line_loader(dataset, sampler, LineCollator(limits.line_height), workers=workers)
    lines = padded = content = 0
    iterator = iter(loader)
    batch = next(iterator)
    first_batch = time.perf_counter()
    count = 1
    while True:
        lines += batch.batch_size
        padded += batch.images.shape[0] * batch.images.shape[3]
        content += int(batch.context_widths().sum())
        if count >= batches:
            break
        batch = next(iterator)
        count += 1
    finished = time.perf_counter()
    workers_memory = [process_memory_mb(child) for child in _children(os.getpid())]
    memory = {
        "main_memory_mb_before_opening": baseline,
        "main_memory_mb_while_loading": process_memory_mb(os.getpid()),
        "worker_memory_mb_max": {
            key: max((m.get(key, 0.0) for m in workers_memory), default=0.0)
            for key in ("rss", "pss", "uss", "anonymous")
        },
    }
    del batch, iterator, loader
    seconds = finished - first_batch
    return {
        "dataset_lines": len(dataset),
        "selected_lines": len(samples),
        "first_batch_size": len(first_ids),
        "open_seconds": round(opened - started, 4),
        "selection_and_first_batch_ids_seconds": round(selected - opened, 4),
        "first_batch_seconds": round(first_batch - started, 4),
        "batches": count,
        "lines": lines,
        "lines_per_second": round(lines / seconds, 1) if seconds > 0 else None,
        "batches_per_second": round((count - 1) / seconds, 2) if seconds > 0 else None,
        "mean_batch_size": round(lines / count, 2),
        "padding_fraction": round(1 - content / padded, 4) if padded else 0.0,
        "workers": workers,
        "cold_cache_bytes_evicted": evicted,
        **memory,
    }
