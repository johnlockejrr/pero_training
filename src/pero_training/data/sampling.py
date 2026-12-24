"""Selection and ordering of samples for training and evaluation.

Samplers work on sample IDs and the numeric index only; records are read later, by the data loader.
Everything is a pure function of the seed, the rank and the world size, so runs are reproducible and a
run continues deterministically after a restart with the same world size (see
`pero_training.data.batching.DynamicBatchSampler.batches`).

* :class:`TrainingSampler`: an endless stream of sample IDs for one rank. Samples are drawn from groups
  (by default one group; with source weights, one group per source) chosen with the given weights. Within
  a group, samples are drawn without replacement (a fresh permutation per pass, partitioned between
  ranks, so ranks see disjoint samples within a pass) or, with ``replacement=True``, uniformly with
  replacement.
* :func:`evaluation_samples`: the samples of one rank for evaluation: a contiguous part of the selection,
  so that every sample is evaluated exactly once across ranks (no padding, no duplicate counting). Ranks
  may get one sample more or less than others.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence

import numpy as np

from pero_training.data.index import IndexFlags, LineIndex

_CHUNK = 4096
NO_FLAGS = IndexFlags(0)


def _rng(*keys: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(keys))))


def select_samples(
    index: LineIndex,
    sources_table: Sequence[str | None],
    splits_table: Sequence[str | None],
    splits: Sequence[str | None] | None = None,
    sources: Sequence[str | None] | None = None,
    require: IndexFlags = NO_FLAGS,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Sorted int64 IDs of samples in the given splits and sources (None = all) that have all
    ``require`` flags (e.g. ``IndexFlags.ALIGNED_SPANS`` for window cropping) and satisfy ``mask``."""
    keep = np.ones(len(index), dtype=bool) if mask is None else np.asarray(mask, dtype=bool).copy()
    if splits is not None:
        ids = [n for n, name in enumerate(splits_table) if name in set(splits)]
        keep &= np.isin(index["split"], ids)
    if sources is not None:
        ids = [n for n, name in enumerate(sources_table) if name in set(sources)]
        keep &= np.isin(index["source"], ids)
    if require:
        keep &= index.has_flags(require)
    return np.flatnonzero(keep).astype(np.int64, copy=False)


def block_permutation(samples: np.ndarray, rng: np.random.Generator, block_size: int) -> np.ndarray:
    """A permutation of ``samples``; with ``block_size > 1`` blocks of consecutive samples stay together
    (in random order, shuffled inside) to improve read locality on slow storage."""
    if block_size <= 1:
        return rng.permutation(samples)
    # Sort by (random position of the sample's block, random key within the block): a few flat arrays,
    # no per-block objects.
    block_position = rng.permutation(-(-len(samples) // block_size))
    keys = block_position[np.arange(len(samples)) // block_size] + rng.random(len(samples))
    return np.asarray(samples[np.argsort(keys, kind="stable")])


class TrainingSampler:
    """Endless, deterministic stream of training sample IDs for one rank (see the module docs).

    ``groups`` assigns each of ``samples`` to a group (e.g. ``index["source"][samples]``) and ``weights``
    gives the sampling weight of each group; groups without a weight are not sampled. Without groups, all
    samples form one group.
    """

    def __init__(
        self,
        samples: np.ndarray,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        groups: np.ndarray | None = None,
        weights: Mapping[int, float] | None = None,
        replacement: bool = False,
        block_size: int = 1,
    ) -> None:
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} outside world size {world_size}")
        samples = np.asarray(samples, dtype=np.int64)
        if groups is None:
            groups = np.zeros(len(samples), dtype=np.int64)
            weights = {0: 1.0}
        elif weights is None:
            raise ValueError("groups need weights")
        assert weights is not None
        self.group_ids = [g for g in sorted(weights) if weights[g] > 0]
        self.members = [samples[groups == g] for g in self.group_ids]
        for group, members in zip(self.group_ids, self.members, strict=True):
            if len(members) < (1 if replacement else world_size):
                raise ValueError(f"group {group} has too few samples ({len(members)}) for {world_size} ranks")
        if not self.group_ids:
            raise ValueError("no samples to draw from (no group with a positive weight)")
        total = sum(weights[g] for g in self.group_ids)
        self.probabilities = np.array([weights[g] / total for g in self.group_ids])
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.replacement = replacement
        self.block_size = block_size

    def _group_stream(self, position: int) -> Iterator[int]:
        members = self.members[position]
        group = self.group_ids[position]
        if self.replacement:
            rng = _rng(self.seed, 1, group, self.rank)
            while True:
                yield from members[rng.integers(0, len(members), _CHUNK)].tolist()
        for epoch in itertools.count():
            # The same permutation on every rank, so the ranks' strided parts are disjoint.
            order = block_permutation(members, _rng(self.seed, 2, group, epoch), self.block_size)
            part = order[self.rank :: self.world_size]
            for start in range(0, len(part), _CHUNK):  # no Python list of a whole pass
                yield from part[start : start + _CHUNK].tolist()

    def __iter__(self) -> Iterator[int]:
        streams = [self._group_stream(p) for p in range(len(self.group_ids))]
        if len(streams) == 1:
            yield from streams[0]
            return
        rng = _rng(self.seed, 3, self.rank)
        while True:
            for position in rng.choice(len(streams), size=_CHUNK, p=self.probabilities).tolist():
                yield next(streams[position])


def source_weights(
    index: LineIndex,
    sources_table: Sequence[str | None],
    samples: np.ndarray,
    weights: Mapping[str, float],
) -> tuple[np.ndarray, dict[int, float]]:
    """Groups (source IDs) of ``samples`` and per-group weights for :class:`TrainingSampler` from weights
    by source name. Sources present in ``samples`` but missing in ``weights`` are an error."""
    groups = index["source"][samples]
    present = {
        sources_table[int(g)] for g in np.flatnonzero(np.bincount(groups, minlength=len(sources_table)))
    }
    missing = sorted(str(s) for s in present if s not in weights)
    if missing:
        raise ValueError(f"no sampling weight for sources {missing}")
    unknown = sorted(set(weights) - {str(s) for s in present})
    if unknown:
        raise ValueError(f"sampling weights for sources without selected samples: {unknown}")
    return groups, {
        n: float(weights[name])
        for n, name in enumerate(sources_table)
        if name is not None and name in weights
    }


def evaluation_samples(samples: np.ndarray, rank: int = 0, world_size: int = 1) -> np.ndarray:
    """The part of ``samples`` evaluated by ``rank``: contiguous, disjoint, covering all samples."""
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} outside world size {world_size}")
    bounds = np.linspace(0, len(samples), world_size + 1).round().astype(np.int64)
    return np.asarray(samples[bounds[rank] : bounds[rank + 1]], dtype=np.int64)
