"""A virtual mixture of independently prepared LMDB datasets, used for training without merging them.

:class:`DatasetMixture` concatenates datasets logically: sample ``i`` of the mixture is sample
``i - offset[d]`` of dataset ``d``. Nothing is copied or re-encoded; index columns are concatenated in
memory on first use (a few bytes per line) and records are read lazily from the member datasets. The
mixture behaves like a :class:`~pero_training.data.lmdb.LineDataset` for samplers, batching, loading and
evaluation:

* Line IDs are qualified by the dataset name, ``"<dataset>/<line_id>"``, so they are unique and stable
  across datasets (evaluation fingerprints of a mixture therefore differ from those of the bare dataset).
* Sources are qualified the same way (``"<dataset>/<source>"``, or the dataset name for records without a
  source), so per-source metrics keep their provenance.
* The index has an additional ``dataset`` column; document, page and region hashes are per dataset, so
  grouping by page is by ``(dataset, page)``.
* Split names are shared: selecting split ``val`` selects it in every dataset that has it (see
  :meth:`DatasetMixture.select` for per-dataset selection).
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pero_training.contracts import LineRecord
from pero_training.data.index import COLUMNS, IndexFlags
from pero_training.data.lmdb import LineDataset
from pero_training.data.sampling import NO_FLAGS, select_samples

SEPARATOR = "/"


def qualified(dataset: str, name: str | None) -> str:
    return dataset if name is None else f"{dataset}{SEPARATOR}{name}"


class MixtureIndex:
    """Index columns of a mixture: the member columns concatenated, with ``source`` and ``split`` mapped
    to the mixture's tables and a ``dataset`` column. Concatenated columns are cached per process."""

    def __init__(self, mixture: DatasetMixture) -> None:
        self.mixture = mixture
        self._columns: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.mixture)

    def __getstate__(self) -> dict[str, Any]:
        return {"mixture": self.mixture, "_columns": {}}

    def __getitem__(self, column: str) -> np.ndarray:
        array = self._columns.get(column)
        if array is not None:
            return array
        datasets = self.mixture.datasets
        if column == "dataset":
            array = np.repeat(np.arange(len(datasets), dtype=np.uint16), [len(d) for d in datasets])
        elif column in ("source", "split"):
            mapping = self.mixture._source_maps if column == "source" else self.mixture._split_maps
            array = np.concatenate(
                [m[d.index[column]] for m, d in zip(mapping, datasets, strict=True)]
            ).astype(np.uint16 if column == "source" else np.uint8)
        elif column in COLUMNS:
            array = np.concatenate([d.index[column] for d in datasets])
        else:
            raise KeyError(f"unknown index column {column!r}")
        self._columns[column] = array
        return array

    def has_flags(self, flags: IndexFlags) -> np.ndarray:
        return np.asarray((self["flags"] & int(flags)) == int(flags))


class DatasetMixture:
    """Datasets by name (``{"brno": LineDataset(...), ...}``, in order) as one dataset."""

    def __init__(self, datasets: Mapping[str, LineDataset]) -> None:
        if not datasets:
            raise ValueError("a mixture needs at least one dataset")
        for name in datasets:
            if not name or SEPARATOR in name:
                raise ValueError(f"invalid dataset name {name!r} (non-empty, without {SEPARATOR!r})")
        self.names: list[str] = list(datasets)
        self.datasets: list[LineDataset] = list(datasets.values())
        lengths = [len(d) for d in self.datasets]
        self.offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        self.sources: list[str | None] = []
        self._source_maps: list[np.ndarray] = []
        for name, dataset in zip(self.names, self.datasets, strict=True):
            self._source_maps.append(np.arange(len(dataset.sources)) + len(self.sources))
            self.sources.extend(qualified(name, source) for source in dataset.sources)
        self.splits: list[str | None] = []
        self._split_maps: list[np.ndarray] = []
        for dataset in self.datasets:
            for split in dataset.splits:
                if split not in self.splits:
                    self.splits.append(split)
            self._split_maps.append(np.array([self.splits.index(s) for s in dataset.splits], dtype=np.int64))
        self.index = MixtureIndex(self)

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def locate(self, sample: int) -> tuple[int, int]:
        """``(dataset number, sample within the dataset)``."""
        if not 0 <= sample < len(self):
            raise IndexError(f"sample {sample} out of range [0, {len(self)})")
        number = int(np.searchsorted(self.offsets, sample, side="right")) - 1
        return number, sample - int(self.offsets[number])

    def metadata(self, sample: int) -> dict[str, Any]:
        number, local = self.locate(sample)
        metadata = dict(self.datasets[number].metadata(local))
        metadata["line_id"] = qualified(self.names[number], metadata["line_id"])
        metadata["source"] = qualified(self.names[number], metadata.get("source"))
        return metadata

    def __getitem__(self, sample: int) -> LineRecord:
        number, local = self.locate(sample)
        record = self.datasets[number][local]
        name = self.names[number]
        return dataclasses.replace(
            record, line_id=qualified(name, record.line_id), source=qualified(name, record.source)
        )

    def __getitems__(self, samples: Sequence[int]) -> list[LineRecord]:
        return [self[int(sample)] for sample in samples]

    def select(self, splits: Mapping[str, Sequence[str]], require: IndexFlags = NO_FLAGS) -> np.ndarray:
        """Sorted mixture sample IDs of the given splits of each named dataset (datasets not named are not
        selected). Split names a dataset does not have are an error."""
        unknown_datasets = sorted(set(splits) - set(self.names))
        if unknown_datasets:
            raise ValueError(f"unknown dataset(s) {unknown_datasets}; the mixture has {self.names}")
        parts = []
        for number, (name, dataset) in enumerate(zip(self.names, self.datasets, strict=True)):
            if name not in splits or not splits[name]:
                continue
            known = {s for s in dataset.splits if s is not None}
            missing = sorted(set(splits[name]) - known)
            if missing:
                raise ValueError(f"dataset {name!r} has no split(s) {missing}; it has {sorted(known)}")
            local = select_samples(
                dataset.index, dataset.sources, dataset.splits, splits[name], require=require
            )
            parts.append(local + self.offsets[number])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def fingerprint(self) -> str:
        """Identifies the member datasets by name and content fingerprint (see
        `pero_training.data.lmdb`), not by path: moving or copying a dataset keeps the fingerprint, a
        rebuilt dataset with different records changes it. A dataset read with an alignment set adds the
        set's fingerprint (`AlignmentSet.fingerprint`), so new alignments change it too. Datasets finished
        without a content fingerprint are an error (add one with ``pero-training data fingerprint``)."""
        digest = hashlib.sha256()
        for name, dataset in zip(self.names, self.datasets, strict=True):
            if dataset.content_fingerprint is None:
                raise ValueError(
                    f"dataset {name!r} ({dataset.path}) has no content fingerprint; add it once with "
                    f"`pero-training data fingerprint {dataset.path}`"
                )
            digest.update(f"{name}\0{dataset.content_fingerprint}\0".encode())
            if dataset.alignments is not None:
                digest.update(f"alignments\0{dataset.alignments.fingerprint()}\0".encode())
        return digest.hexdigest()[:16]

    def close(self) -> None:
        for dataset in self.datasets:
            dataset.close()
