"""Training and validation data of a run: the dataset mixture, sample selection, sampling and loaders."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pero_training.augment import RecordAugmenter
from pero_training.config import Config
from pero_training.data.batching import BatchLimits, DynamicBatchSampler, LineCollator, line_loader
from pero_training.data.index import IndexFlags
from pero_training.data.lmdb import LineDataset
from pero_training.data.mixed import BatchKinds, MixedBatchSampler, MixedCollator, mixed_loader
from pero_training.data.mixture import DatasetMixture
from pero_training.data.sampling import TrainingSampler, _rng
from pero_training.data.windows import PageWindows, WindowCollator, WindowSettings
from pero_training.models.factory import layout_kind
from pero_training.text.tokenizer import CharTokenizer, tokenizer_from_config
from pero_training.text.vocabulary import Vocabulary, VocabularyError

#: Joins the lines of a window's label (`pero_training.data.windows`).
LINE_SEPARATOR = "\n"


def open_mixture(config: Config) -> DatasetMixture:
    if not config.data.datasets:
        raise ValueError("no training data: configure data.datasets")
    return DatasetMixture(
        {entry.name: LineDataset(entry.path, entry.alignments) for entry in config.data.datasets}
    )


def load_vocabulary(path: str | Path) -> Vocabulary:
    """A vocabulary from a JSON list of symbols or a PERO ``ocr_engine.json``."""
    import json

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VocabularyError(f"cannot read vocabulary {path}: {error}") from None
    if isinstance(data, dict):
        return Vocabulary.from_pero_engine(path)
    return Vocabulary.from_json(data)


def new_tokenizer(config: Config) -> CharTokenizer:
    """The tokenizer of a new model: ``training.vocabulary``, with the line separator of windows appended
    if the run uses windows and the vocabulary lacks it."""
    if config.training.vocabulary is None:
        raise ValueError("training from scratch needs training.vocabulary (or --init CHECKPOINT)")
    vocabulary = load_vocabulary(config.training.vocabulary)
    if config.data.uses_windows and LINE_SEPARATOR not in vocabulary:
        vocabulary = Vocabulary([*vocabulary, LINE_SEPARATOR])
    return tokenizer_from_config(vocabulary, layout_kind(config.model), config.text)


def check_window_tokenizer(config: Config, tokenizer: CharTokenizer) -> None:
    """A run with windows needs the line separator among the model's characters."""
    if config.data.uses_windows and LINE_SEPARATOR not in tokenizer.vocabulary:
        raise ValueError(
            "data.windows needs the line separator (\\n) in the vocabulary, and the model of the checkpoint "
            "does not have it; set training.finetune.extend_vocabulary, train a new model, or initialize its "
            "encoder (--init-encoder)"
        )


def window_settings(config: Config) -> WindowSettings:
    windows = config.data.windows
    return WindowSettings(
        width=windows.width,
        gap=windows.gap,
        line_height=config.preprocessing.line_height,
        min_lines=windows.min_lines,
        edge_margin=windows.edge_margin,
        min_confidence=windows.min_confidence,
        separator=LINE_SEPARATOR,
    )


def windows_per_batch(config: Config) -> int:
    """``data.windows.max_samples``, or as many windows as ``data.max_pixels`` allows (at least one), at
    most ``data.max_samples``."""
    data = config.data
    if data.windows.max_samples is not None:
        return data.windows.max_samples
    if data.max_pixels is None:
        return data.max_samples
    pixels = config.preprocessing.line_height * data.windows.width
    return max(1, min(data.max_samples, data.max_pixels // pixels))


def training_limits(config: Config) -> BatchLimits:
    data = config.data
    return BatchLimits(
        line_height=config.preprocessing.line_height,
        max_samples=data.max_samples,
        max_pixels=data.max_pixels,
        max_target_length=data.max_target_length,
        normalization=config.text.normalization,
        width_factor=config.augmentation.geometry.width_factor,
    )


def validation_limits(config: Config) -> BatchLimits:
    data = config.data
    return BatchLimits(
        line_height=config.preprocessing.line_height,
        max_samples=data.max_samples,
        max_pixels=data.validation_max_pixels or data.max_pixels,
        normalization=config.text.normalization,
    )


@dataclass
class RunData:
    """Selected samples of a run. ``train`` excludes lines that cannot fit a training batch alone
    (counted in ``too_large``); ``validation`` is evaluated by the shared evaluator, which reports its own
    exclusions."""

    mixture: DatasetMixture
    train: np.ndarray
    validation: np.ndarray
    too_large: int
    window_train: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    window_validation: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def describe(self) -> dict[str, Any]:
        datasets = self.mixture.index["dataset"]
        return {
            "fingerprint": self.mixture.fingerprint(),
            "datasets": {
                name: {
                    "path": str(dataset.path.resolve()),
                    "lines": len(dataset),
                    "train": int((datasets[self.train] == number).sum()),
                    "validation": int((datasets[self.validation] == number).sum()),
                    **(
                        {
                            "alignments": str(dataset.alignments.path.resolve()),
                            "alignments_fingerprint": dataset.alignments.fingerprint(),
                        }
                        if dataset.alignments is not None
                        else {}
                    ),
                }
                for number, (name, dataset) in enumerate(
                    zip(self.mixture.names, self.mixture.datasets, strict=True)
                )
            },
            "train_too_large": self.too_large,
            "window_train_lines": len(self.window_train),
            "window_validation_lines": len(self.window_validation),
        }


#: Crop settings that define what a stored line shows (margins and min_width do not).
CROP_GEOMETRY = (
    "height",
    "mode",
    "vertical_scale",
    "baseline_position",
    "top_padding",
    "horizontal_padding",
    "smoothing_sigma",
    "cropper",
)


def recorded_crop_settings(settings: dict[str, Any] | None) -> dict[str, Any] | None:
    """The crop settings a dataset was cropped with, also through conversions (``data convert`` keeps the
    source dataset's settings as ``source_settings``); None for line-list imports."""
    while settings:
        if settings.get("crop") is not None:
            return dict(settings["crop"])
        settings = settings.get("source_settings")
    return None


def check_crop_geometry(config: Config, mixture: DatasetMixture) -> None:
    """The run's ``crop`` section must describe its datasets: it is stored with the model and defines how
    lines are cropped at inference (e.g. ``line_vertical_scale`` of a PERO OCR export). Datasets without
    recorded crop settings (imported line lists) are not checked. Datasets prepared before the cropper
    was recorded were cropped by ``curved-arc@1``, the only version so far."""
    ours = config.crop.model_dump(mode="json")
    for name, dataset in zip(mixture.names, mixture.datasets, strict=True):
        stored = recorded_crop_settings(dataset.meta.get("settings"))
        if stored is None:
            continue
        stored.setdefault("cropper", "curved-arc@1")
        differ = [
            f"{key} {stored.get(key)} vs {ours[key]}" for key in CROP_GEOMETRY if stored.get(key) != ours[key]
        ]
        if differ:
            raise ValueError(
                f"dataset {name} was cropped with other crop settings than the run's crop section "
                f"(dataset vs run: {', '.join(differ)}); set crop.* to the dataset's values"
            )


def select_run_data(config: Config, mixture: DatasetMixture) -> RunData:
    check_crop_geometry(config, mixture)
    entries = config.data.datasets
    train = mixture.select({e.name: e.train_splits for e in entries if e.weight > 0})
    if len(train) == 0:
        raise ValueError("no training lines selected (check train_splits and weights)")
    fits = training_limits(config).fits_alone(mixture.index, train)  # type: ignore[arg-type]
    too_large = int((~fits).sum())
    train = train[fits]
    if len(train) == 0:
        raise ValueError(f"none of the {too_large} training lines fits the batch limits (data.max_*)")
    validation = mixture.select({e.name: e.validation_splits for e in entries})
    overlap = np.intersect1d(train, validation)
    if len(overlap):
        raise ValueError(f"{len(overlap)} lines are selected for both training and validation")
    lines = config.data.validation_lines
    if lines is not None and lines < len(validation):
        chosen = _rng(config.run.seed, 4).choice(len(validation), size=lines, replace=False)
        validation = np.sort(validation[chosen])
    data = RunData(mixture, train, validation, too_large)
    sampling_groups(config, data)  # validate the weights now, not when the loader starts
    if config.data.uses_windows:
        # Windows use only lines with alignment spans: others would make every window showing them rejected.
        aligned = mixture.index.has_flags(IndexFlags.ALIGNED_SPANS)
        data.window_train = train[aligned[train]]
        # All validation lines: a random subset (data.validation_lines) would break up the pages.
        full_validation = mixture.select({e.name: e.validation_splits for e in entries})
        data.window_validation = full_validation[aligned[full_validation]]
        if config.data.windows.fraction > 0 and len(data.window_train) == 0:
            raise ValueError(
                "data.windows.fraction > 0, but no training line has an alignment "
                "(data.datasets[].alignments)"
            )
        if config.data.windows.validation_windows and len(data.window_validation) == 0:
            raise ValueError("data.windows.validation_windows > 0, but no validation line has an alignment")
    return data


def sampling_groups(config: Config, data: RunData) -> tuple[np.ndarray, dict[int, float]]:
    """Sampling groups of the training lines and their weights for :class:`TrainingSampler`.

    A dataset without ``source_weights`` is one group with its ``weight`` (group ID = dataset number).
    A dataset with ``source_weights`` has one group per source, with weight
    ``weight * source_weight / (sum of the source weights of the dataset)`` (group ID = number of datasets +
    mixture source ID). So a line comes from dataset ``d`` with probability ``weight[d] / Σ weight``, and,
    within ``d``, from source ``s`` with probability ``source_weight[s] / Σ source_weight[d]``. Every source
    of such a dataset that has training lines must have a weight; weights of sources without training lines
    are errors (typos).
    """
    mixture = data.mixture
    datasets = mixture.index["dataset"][data.train].astype(np.int64)
    sources = mixture.index["source"][data.train].astype(np.int64)
    groups = datasets.copy()
    weights: dict[int, float] = {}
    offset = len(mixture.datasets)
    for number, entry in enumerate(config.data.datasets):
        mine = datasets == number
        if not mine.any():
            continue
        if entry.source_weights is None:
            weights[number] = entry.weight
            continue
        local_names = mixture.datasets[number].sources
        first = int(mixture._source_maps[number][0]) if len(local_names) else 0
        present = {local_names[int(s) - first] for s in np.unique(sources[mine])}
        missing = sorted(str(s) for s in present if s is None or s not in entry.source_weights)
        if missing:
            raise ValueError(f"dataset {entry.name!r}: no source weight for source(s) {missing}")
        unknown = sorted(set(entry.source_weights) - {s for s in present if s is not None})
        if unknown:
            raise ValueError(
                f"dataset {entry.name!r}: source weights for sources without training lines {unknown}"
            )
        total = sum(entry.source_weights[str(s)] for s in present)
        if total <= 0:
            raise ValueError(f"dataset {entry.name!r}: the source weights of its training lines are all zero")
        groups[mine] = offset + sources[mine]
        for source in present:
            group = offset + first + local_names.index(source)
            weights[group] = entry.weight * entry.source_weights[str(source)] / total
    return groups, weights


def training_sampler(config: Config, data: RunData, rank: int, world_size: int) -> TrainingSampler:
    """Draws groups (datasets, or sources within datasets; see :func:`sampling_groups`) with their
    weights; within a group, per pass or with replacement."""
    groups, weights = sampling_groups(config, data)
    return TrainingSampler(
        data.train,
        seed=config.run.seed,
        rank=rank,
        world_size=world_size,
        groups=groups,
        weights=weights,
        replacement=config.data.replacement,
        block_size=config.data.block_size,
    )


def training_loader(
    config: Config, data: RunData, rank: int, world_size: int, start: int, pin_memory: bool
) -> torch.utils.data.DataLoader[Any]:
    """The endless batch stream of ``rank``, from batch number ``start`` (resume): deterministic given
    the seed, the rank and the world size; augmentation seeds follow the batch numbers."""
    sampler = DynamicBatchSampler(
        data.mixture.index,  # type: ignore[arg-type]
        training_sampler(config, data, rank, world_size),
        training_limits(config),
        pool_size=config.data.pool_size,
        shuffle=True,
        seed=config.run.seed,
        rank=rank,
        start=start,
    )
    augmentation = config.augmentation
    active = augmentation.geometry.probability > 0 or augmentation.pixel.jpeg.probability > 0
    augment = RecordAugmenter(augmentation) if active else None
    collate = LineCollator(
        config.preprocessing.line_height,
        config.preprocessing.channel_order,
        augment=augment,
        seed=config.run.seed,
    )
    fraction = config.data.windows.fraction
    if fraction == 0:
        return line_loader(data.mixture, sampler, collate, workers=config.data.workers, pin_memory=pin_memory)
    settings = window_settings(config)
    windows = PageWindows(data.mixture, settings, data.window_train, seed=config.run.seed, augment=augment)
    mixed = MixedBatchSampler(
        sampler if fraction < 1 else None,
        BatchKinds(fraction, config.run.seed, rank),
        windows_per_batch(config),
        rank=rank,
        world_size=world_size,
        start=start,
    )
    window_collate = WindowCollator(settings, config.preprocessing.channel_order, seed=config.run.seed)
    return mixed_loader(
        data.mixture,
        windows,
        mixed,
        MixedCollator(collate, window_collate),
        workers=config.data.workers,
        pin_memory=pin_memory,
    )


def validation_windows(config: Config, data: RunData) -> PageWindows | None:
    """The validation windows of a run (numbers ``0 .. data.windows.validation_windows - 1``; without
    augmentation), or None."""
    if not config.data.windows.validation_windows:
        return None
    return PageWindows(
        data.mixture, window_settings(config), data.window_validation, seed=config.run.seed + 1
    )
