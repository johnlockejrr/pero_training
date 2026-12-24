"""Startup time and memory of sample selection, sampling and batching on a large synthetic index.

    uv run python benchmarks/synthetic_index.py --lines 10000000 --directory /tmp/index

Only the index is synthetic (no records); record loading is measured by ``pero-training data benchmark``
on real datasets.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

from pero_training.data.batching import BatchLimits, DynamicBatchSampler
from pero_training.data.index import LineIndex
from pero_training.data.sampling import TrainingSampler, select_samples, source_weights
from pero_training.data.stats import process_memory_mb
from pero_training.testing.datasets import synthetic_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lines", type=int, default=10_000_000)
    parser.add_argument("--directory", required=True, help="where to write the synthetic index")
    parser.add_argument("--batches", type=int, default=1000)
    args = parser.parse_args()
    path = Path(args.directory)
    if not (path / "width.npy").exists():
        started = time.perf_counter()
        synthetic_index(path, args.lines)
        print(f"wrote index in {time.perf_counter() - started:.1f} s")
    before = process_memory_mb(os.getpid())
    times = {}
    started = time.perf_counter()
    index = LineIndex(path, args.lines)
    sources = ["s0", "s1", "s2"]
    samples = select_samples(index, sources, [None])
    times["selection_s"] = time.perf_counter() - started
    limits = BatchLimits(
        line_height=48, max_samples=64, max_pixels=64 * 48 * 1000, max_target_length=64 * 100
    )
    samples = samples[limits.fits_alone(index, samples)]
    groups, weights = source_weights(index, sources, samples, {"s0": 1.0, "s1": 1.0, "s2": 2.0})
    times["selection_and_weights_s"] = time.perf_counter() - started
    sampler = DynamicBatchSampler(
        index, TrainingSampler(samples, seed=0, groups=groups, weights=weights), limits, pool_size=4096
    )
    batches = iter(sampler)
    next(batches)
    times["first_batch_ids_s"] = time.perf_counter() - started
    started = time.perf_counter()
    count = sum(len(batch) for batch in itertools.islice(batches, args.batches))
    elapsed = time.perf_counter() - started
    times["batch_ids_per_s"] = args.batches / elapsed
    times["sample_ids_per_s"] = count / elapsed
    started = time.perf_counter()
    next(iter(sampler.batches(start=10_000)))
    times["skip_10000_batches_s"] = time.perf_counter() - started
    result = {
        "lines": args.lines,
        "selected": len(samples),
        **{k: round(v, 3) for k, v in times.items()},
        "memory_mb_before": before,
        "memory_mb_after": process_memory_mb(os.getpid()),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
