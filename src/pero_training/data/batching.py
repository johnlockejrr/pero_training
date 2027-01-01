"""Width-aware dynamic batching and collation of line records into :class:`LineBatch`.

Batches are formed from the numeric index, before any record is read: a pool of samples is sorted by
model-input width and cut greedily into batches that respect :class:`BatchLimits` (samples, padded
pixels, padded visual tokens, padded text length). With shuffling, the batches of a pool are emitted in
random order. Limits are on padded sizes because those determine memory and compute.

A sample that does not fit the limits alone is never truncated or trimmed: select only fitting samples
(:meth:`BatchLimits.fits_alone`, reported by the caller) or the sampler raises an error.

Data loading uses a map-style dataset with these batches as the DataLoader's ``batch_sampler``: the
sampler runs in the main process of each rank, workers only read and collate the samples they are given,
and the DataLoader returns batches in sampler order regardless of the number of workers.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
import torch

from pero_training.contracts import LineBatch, LineRecord, SamplePlacement
from pero_training.data.index import LineIndex, string_hash


def batch_seed(seed: int, sample_ids: Sequence[str], stream: int = 0, position: int | None = None) -> int:
    """A 63-bit seed from the run ``seed``, the batch's sample IDs, a ``stream`` number (separating the
    random streams of augmentation stages) and the batch's ``position`` in the batch stream. Batches and
    their positions are deterministic given the sampler, so seeds do not depend on loader workers and are
    reproduced on resume; the position gives a recurring batch (e.g. a single long line) a new draw."""
    entropy = [seed, string_hash("\n".join(sample_ids)), stream]
    if position is not None:
        entropy.append(position)
    return int(np.random.SeedSequence(entropy).generate_state(1, np.uint64)[0] >> np.uint64(1))


class NumberedRecords(list[LineRecord]):
    """The records of a batch together with the batch's position in the batch stream (``number``)."""

    def __init__(self, records: Iterable[LineRecord], number: int) -> None:
        super().__init__(records)
        self.number = number


class _NumberedBatches:
    """Batches of a batch sampler as ``(batch number, sample)`` pairs, numbered from the sampler's
    ``start`` (so that numbers continue after a resume)."""

    def __init__(self, batch_sampler: Iterable[list[int]]) -> None:
        self.batch_sampler = batch_sampler

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        start = int(getattr(self.batch_sampler, "start", 0))
        for number, batch in enumerate(self.batch_sampler, start=start):
            yield [(number, sample) for sample in batch]


class _NumberedDataset:
    """Reads the samples of numbered batches and returns them as :class:`NumberedRecords`."""

    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitems__(self, keys: Sequence[tuple[int, int]]) -> NumberedRecords:
        samples = [sample for _, sample in keys]
        read = getattr(self.dataset, "__getitems__", None)
        records = read(samples) if read is not None else [self.dataset[s] for s in samples]
        return NumberedRecords(records, keys[0][0])


def input_widths(widths: np.ndarray, heights: np.ndarray, line_height: int) -> np.ndarray:
    """Model-input widths of crops resized to ``line_height`` with their aspect ratio kept: the smallest
    whole number of columns that contains the scaled crop, ``ceil(width * line_height / height)`` (as
    :class:`LineCollator` produces and `SamplePlacement.whole_line` expects). Exact integer arithmetic."""
    scaled = np.asarray(widths, dtype=np.int64) * line_height
    return np.asarray(np.maximum(1, -(-scaled // np.asarray(heights, dtype=np.int64))), dtype=np.int64)


@dataclass(frozen=True, slots=True)
class BatchLimits:
    """Limits of one batch. ``None`` disables a limit.

    * ``max_samples``: number of samples;
    * ``max_pixels``: padded input pixels, ``samples * max input width * line_height``;
    * ``max_visual_tokens``: padded visual tokens, ``samples * ceil(max input width / visual_stride)``;
    * ``max_target_length``: padded targets, ``samples * max target length``. The target length of a
      sample is the length of its text after ``normalization`` (the number of character tokens; NFC can
      make a text longer than its raw form) plus ``target_overhead`` special tokens per sample (e.g. 1
      for an EOS appended to decoder targets; 0 for CTC).

    ``width_factor`` multiplies input widths before they are checked against the limits: set it to the
    largest widening of geometric augmentation (`GeometryAugmentation.width_factor`).
    """

    line_height: int = 48
    max_samples: int = 32
    max_pixels: int | None = None
    max_visual_tokens: int | None = None
    visual_stride: int | None = None
    max_target_length: int | None = None
    normalization: Literal["nfc", "identity"] = "nfc"
    target_overhead: int = 0
    width_factor: float = 1.0  # headroom for augmentation that widens lines (GeometryAugmentation)

    def __post_init__(self) -> None:
        if self.max_visual_tokens is not None and not self.visual_stride:
            raise ValueError("max_visual_tokens needs visual_stride")
        if self.max_samples < 1:
            raise ValueError("max_samples must be at least 1")
        if self.target_overhead < 0:
            raise ValueError("target_overhead must not be negative")
        if self.width_factor < 1:
            raise ValueError("width_factor must be >= 1")

    def packing_widths(self, widths: np.ndarray, heights: np.ndarray) -> np.ndarray:
        """Input widths used against the limits: :func:`input_widths` times ``width_factor``, rounded up,
        plus one column for the rounding of the augmented width before resizing, so that batches stay
        within the limits when augmentation widens their lines."""
        result = input_widths(widths, heights, self.line_height)
        if self.width_factor == 1:
            return result
        return np.asarray(np.ceil(result * self.width_factor), dtype=np.int64) + 1

    def target_lengths(self, index: LineIndex, samples: np.ndarray | slice = slice(None)) -> np.ndarray:
        """Target lengths of ``samples`` (default: all) in character tokens, special tokens included."""
        column = "nfc_length" if self.normalization == "nfc" else "text_length"
        return np.asarray(index[column][samples], dtype=np.int64) + self.target_overhead

    def fits(self, samples: int, max_width: int, max_text: int) -> bool:
        if samples > self.max_samples:
            return False
        if self.max_pixels is not None and samples * max_width * self.line_height > self.max_pixels:
            return False
        if self.max_visual_tokens is not None:
            assert self.visual_stride is not None
            if samples * math.ceil(max_width / self.visual_stride) > self.max_visual_tokens:
                return False
        return not (self.max_target_length is not None and samples * max_text > self.max_target_length)

    def fits_alone(self, index: LineIndex, samples: np.ndarray) -> np.ndarray:
        """Bool mask of ``samples`` that fit these limits as a batch of one."""
        # Computed over whole columns (sequential reads) and then indexed: faster than gathering columns.
        widths = self.packing_widths(index["width"], index["height"])
        ok = np.ones(len(index), dtype=bool)
        if self.max_pixels is not None:
            ok &= widths * self.line_height <= self.max_pixels
        if self.max_visual_tokens is not None:
            assert self.visual_stride is not None
            ok &= -(-widths // self.visual_stride) <= self.max_visual_tokens
        if self.max_target_length is not None:
            ok &= self.target_lengths(index) <= self.max_target_length
        return np.asarray(ok[samples])


def pack(widths: np.ndarray, texts: np.ndarray, limits: BatchLimits) -> list[np.ndarray]:
    """Cut samples (given by their input widths and target lengths, in the order to be packed) greedily into
    consecutive batches within ``limits``; returns positions of each batch."""
    batches: list[np.ndarray] = []
    start, max_width, max_text = 0, 0, 0
    for position, (width, text) in enumerate(zip(widths.tolist(), texts.tolist(), strict=True)):
        if not limits.fits(1, width, text):
            raise ValueError(
                f"a sample (input width {width}, target length {text}) does not fit the batch limits alone; "
                "select samples with BatchLimits.fits_alone"
            )
        new_width, new_text = max(max_width, width), max(max_text, text)
        if position > start and not limits.fits(position - start + 1, new_width, new_text):
            batches.append(np.arange(start, position))
            start, new_width, new_text = position, width, text
        max_width, max_text = new_width, new_text
    if start < len(widths):
        batches.append(np.arange(start, len(widths)))
    return batches


class DynamicBatchSampler:
    """Batches of sample IDs from a stream of samples (e.g. a :class:`TrainingSampler` or the evaluation
    samples of a rank), formed by pools of ``pool_size`` samples sorted by input width.

    With ``shuffle``, batches of a pool are emitted in an order drawn from ``(seed, rank, pool number)``.
    Iterating gives the batches from the start of the stream; :meth:`batches` can start later, which is
    how a training run resumes: it skips the batches it has consumed (record reading is not needed for
    skipping, only the index). ``start`` sets where iteration (e.g. by a DataLoader) begins. A finite
    stream gives finite batches; an endless one endless batches.
    """

    def __init__(
        self,
        index: LineIndex,
        samples: Iterable[int],
        limits: BatchLimits,
        pool_size: int = 2048,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        start: int = 0,
    ) -> None:
        self.index = index
        self.start = start
        self.samples = samples
        self.limits = limits
        self.pool_size = pool_size
        self.shuffle = shuffle
        self.seed, self.rank = seed, rank

    def batches(self, start: int = 0) -> Iterator[list[int]]:
        """Batches from batch number ``start`` on."""
        stream = iter(self.samples)
        produced = 0
        for pool_number in itertools.count():
            pool = np.fromiter(itertools.islice(stream, self.pool_size), dtype=np.int64)
            if len(pool) == 0:
                return
            widths = self.limits.packing_widths(self.index["width"][pool], self.index["height"][pool])
            texts = self.limits.target_lengths(self.index, pool)
            order = np.lexsort((texts, widths))  # by width, then target length; stable
            batches = pack(widths[order], texts[order], self.limits)
            if self.shuffle:
                rng = np.random.Generator(
                    np.random.PCG64(np.random.SeedSequence([self.seed, self.rank, pool_number]))
                )
                batches = [batches[i] for i in rng.permutation(len(batches))]
            if produced + len(batches) <= start:
                produced += len(batches)
                continue
            for batch in batches:
                if produced >= start:
                    yield pool[order[batch]].tolist()
                produced += 1

    def __iter__(self) -> Iterator[list[int]]:
        return self.batches(self.start)


class LineCollator:
    """Collates records into a :class:`LineBatch` of ``uint8`` images: each crop is resized to
    ``line_height`` keeping its aspect ratio (width per :func:`input_widths`) and padded on the right with
    zeros. Conversion to float happens on the training device (`pero_training.augment.model_input`).
    Slices use the actual horizontal scale ``resized width / crop width``, so crop x maps exactly onto
    the resized columns (it differs from ``line_height / crop height`` by under one column overall).

    Stored margins are dropped: only the plain crop is used, unless ``augment`` (training-time
    augmentation, `pero_training.augment.RecordAugmenter`) transforms a record first; it may use the
    margins. Its random draws are seeded from ``seed`` and the batch's line IDs (`batch_seed`).
    """

    def __init__(
        self,
        line_height: int = 48,
        channel_order: Literal["bgr", "rgb"] = "bgr",
        augment: Callable[[LineRecord, np.random.Generator], LineRecord] | None = None,
        seed: int = 0,
    ) -> None:
        self.line_height = line_height
        self.channel_order = channel_order
        self.augment = augment
        self.seed = seed

    def __call__(self, records: Sequence[LineRecord]) -> LineBatch:
        """Collate ``records``; :class:`NumberedRecords` (from :func:`line_loader`) also give the batch
        position, which enters the seeds of augmentation."""
        position = getattr(records, "number", None)
        ids = tuple(r.line_id for r in records)
        if self.augment is not None:
            rng = np.random.default_rng(batch_seed(self.seed, ids, 0, position))
            records = [self.augment(record, rng) for record in records]
        heights = np.array([r.plain_height for r in records])
        widths = input_widths(np.array([r.plain_width for r in records]), heights, self.line_height)
        images = np.zeros((len(records), self.line_height, int(widths.max()), 3), dtype=np.uint8)
        placements = []
        for row, (record, width) in enumerate(zip(records, widths.tolist(), strict=True)):
            image = record.plain_image()
            if image.shape[:2] != (self.line_height, width):
                shrink = width < record.plain_width
                interpolation = cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
                image = cv2.resize(image, (width, self.line_height), interpolation=interpolation)
            images[row, :, :width] = image
            # The actual horizontal scale: the crop's columns fill all `width` resized columns exactly.
            scale = width / record.plain_width
            placements.append(
                SamplePlacement.whole_line(record.line_id, record.plain_width, len(record.text), scale)
            )
        if self.channel_order == "rgb":
            images = images[..., ::-1]
        tensor = torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2)))
        return LineBatch(
            images=tensor,
            placements=tuple(placements),
            sample_ids=tuple(r.line_id for r in records),
            texts=tuple(r.text for r in records),
            seed=batch_seed(self.seed, ids, 1, position),
        )


def limit_worker_threads(worker: int) -> None:
    """``worker_init_fn`` of the loaders: one OpenCV thread per worker (PyTorch already gives each worker
    one torch thread). Parallelism comes from the workers; pools of one thread per core in every worker
    only compete for the cores."""
    cv2.setNumThreads(1)


def line_loader(
    dataset: Any,
    batch_sampler: Iterable[list[int]],
    collate: LineCollator,
    workers: int = 0,
    prefetch_factor: int = 2,
    pin_memory: bool = False,
) -> torch.utils.data.DataLoader[Any]:
    """A DataLoader reading the batches of ``batch_sampler`` from ``dataset`` (e.g. a
    `pero_training.data.lmdb.LineDataset`). Each worker opens its own shard handles. ``pin_memory`` pins
    the ``uint8`` batches for asynchronous copies to a GPU. Batches are numbered from the sampler's
    ``start`` and the collator receives the number (:class:`NumberedRecords`) for seeding."""
    return torch.utils.data.DataLoader(
        _NumberedDataset(dataset),  # type: ignore[arg-type]
        batch_sampler=_NumberedBatches(batch_sampler),
        collate_fn=collate,
        num_workers=workers,
        prefetch_factor=prefetch_factor if workers else None,
        persistent_workers=workers > 0,
        pin_memory=pin_memory,
        worker_init_fn=limit_worker_threads if workers else None,
    )
