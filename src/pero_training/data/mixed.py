"""A training batch stream that mixes batches of single lines with batches of multi-line windows.

Whether batch number ``n`` of a rank is a window batch is a pure function of the seed, the rank and
``n`` (:class:`BatchKinds`), so the stream is deterministic and a resumed run continues it exactly: the
numbers of line and window batches before the resume point are counted, the line sampler skips its
consumed batches, and window batches continue with the next window numbers. Window numbers are
disjoint between ranks.

Line batches come from a :class:`~pero_training.data.batching.DynamicBatchSampler` and are collated by a
:class:`~pero_training.data.batching.LineCollator`; window batches have a fixed number of windows drawn
by :class:`~pero_training.data.windows.PageWindows` and are collated by a
:class:`~pero_training.data.windows.WindowCollator`. Both give a :class:`LineBatch`, so models and
objectives do not distinguish them.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch

from pero_training.contracts import LineBatch
from pero_training.data.batching import (
    DynamicBatchSampler,
    LineCollator,
    NumberedRecords,
    limit_worker_threads,
)
from pero_training.data.windows import PageWindows, Window, WindowCollator

LINES, WINDOWS = "l", "w"
_CHUNK = 4096


class BatchKinds:
    """Batch ``n`` of ``rank`` is a window batch with probability ``fraction``, independently of the others
    (uniform numbers drawn per chunk of batch numbers, so any ``n`` is computed without the ones before)."""

    def __init__(self, fraction: float, seed: int, rank: int = 0) -> None:
        if not 0 <= fraction <= 1:
            raise ValueError(f"fraction {fraction} outside [0, 1]")
        self.fraction, self.seed, self.rank = fraction, seed, rank
        self._cache: dict[int, np.ndarray] = {}

    def _chunk(self, number: int) -> np.ndarray:
        chunk = self._cache.get(number)
        if chunk is None:
            rng = np.random.Generator(
                np.random.PCG64(np.random.SeedSequence([self.seed, 8, self.rank, number]))
            )
            chunk = rng.random(_CHUNK) < self.fraction
            self._cache = {number: chunk}  # one chunk is enough for sequential access
        return chunk

    def is_window(self, n: int) -> bool:
        if self.fraction in (0, 1):
            return self.fraction == 1
        return bool(self._chunk(n // _CHUNK)[n % _CHUNK])

    def windows_before(self, n: int) -> int:
        """Number of window batches among batches ``0 .. n-1``."""
        if self.fraction in (0, 1):
            return n if self.fraction == 1 else 0
        full, rest = divmod(n, _CHUNK)
        count = 0
        for number in range(full):
            rng = np.random.Generator(
                np.random.PCG64(np.random.SeedSequence([self.seed, 8, self.rank, number]))
            )
            count += int((rng.random(_CHUNK) < self.fraction).sum())
        return count + int(self._chunk(full)[:rest].sum()) if rest else count


class MixedBatchSampler:
    """Batches of ``(batch number, kind, ID)`` keys from batch number ``start`` on: line sample IDs from
    ``lines`` for line batches, window numbers for window batches (``windows_per_batch`` each)."""

    def __init__(
        self,
        lines: DynamicBatchSampler | None,
        kinds: BatchKinds,
        windows_per_batch: int,
        rank: int = 0,
        world_size: int = 1,
        start: int = 0,
    ) -> None:
        if lines is None and kinds.fraction < 1:
            raise ValueError("line batches need a line sampler")
        if windows_per_batch < 1:
            raise ValueError("windows_per_batch must be at least 1")
        self.lines, self.kinds, self.windows_per_batch = lines, kinds, windows_per_batch
        self.rank, self.world_size, self.start = rank, world_size, start

    def __iter__(self) -> Iterator[list[tuple[int, str, int]]]:
        window_batches = self.kinds.windows_before(self.start)
        line_batches = (
            iter(self.lines.batches(self.start - window_batches)) if self.lines is not None else iter(())
        )
        n = self.start
        while True:
            if self.kinds.is_window(n):
                first = (window_batches * self.world_size + self.rank) * self.windows_per_batch
                yield [(n, WINDOWS, first + i) for i in range(self.windows_per_batch)]
                window_batches += 1
            else:
                batch = next(line_batches, None)
                if batch is None:
                    return
                yield [(n, LINES, sample) for sample in batch]
            n += 1


class NumberedWindows(list[Window]):
    """The windows of a batch together with the batch's position in the batch stream (``number``)."""

    def __init__(self, windows: Sequence[Window], number: int) -> None:
        super().__init__(windows)
        self.number = number


class MixedDataset:
    """Reads the lines (records of ``dataset``) or windows (of ``windows``) of a mixed batch."""

    def __init__(self, dataset: Any, windows: PageWindows | None) -> None:
        self.dataset, self.windows = dataset, windows

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitems__(self, keys: Sequence[tuple[int, str, int]]) -> NumberedRecords | NumberedWindows:
        number, kind = keys[0][0], keys[0][1]
        ids = [key[2] for key in keys]
        if kind == WINDOWS:
            assert self.windows is not None
            return NumberedWindows([self.windows[i] for i in ids], number)
        read = getattr(self.dataset, "__getitems__", None)
        return NumberedRecords(read(ids) if read is not None else [self.dataset[i] for i in ids], number)


class MixedCollator:
    """Collates line batches with ``lines`` and window batches with ``windows``."""

    def __init__(self, lines: LineCollator, windows: WindowCollator | None) -> None:
        self.lines, self.windows = lines, windows

    def __call__(self, items: NumberedRecords | NumberedWindows) -> LineBatch:
        if isinstance(items, NumberedWindows):
            assert self.windows is not None
            return self.windows(items)
        return self.lines(items)


def mixed_loader(
    dataset: Any,
    windows: PageWindows | None,
    sampler: MixedBatchSampler,
    collate: MixedCollator,
    workers: int = 0,
    prefetch_factor: int = 2,
    pin_memory: bool = False,
) -> torch.utils.data.DataLoader[Any]:
    """A DataLoader over the batches of ``sampler`` (cf. `pero_training.data.batching.line_loader`)."""
    return torch.utils.data.DataLoader(
        MixedDataset(dataset, windows),  # type: ignore[arg-type]
        batch_sampler=sampler,
        collate_fn=collate,  # type: ignore[arg-type]
        num_workers=workers,
        prefetch_factor=prefetch_factor if workers else None,
        persistent_workers=workers > 0,
        pin_memory=pin_memory,
        worker_init_fn=limit_worker_threads if workers else None,
    )
