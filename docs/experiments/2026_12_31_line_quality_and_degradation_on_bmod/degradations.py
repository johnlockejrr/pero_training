"""CER of a trained model on validation lines under fixed degradations, by the sharpness of the line, and how
well image statistics measured after the degradation predict the errors.

    python degradations.py DATASET CHECKPOINT SHARPNESS_JSON OUTPUT_JSON

``SHARPNESS_JSON``: the output of ``sharpness_and_cer.py``. 400 random lines of each sharpness decile are
degraded with fixed strengths (the pixel augmenter with one or more operations at probability 1). If
``OUTPUT_JSON`` exists, its per-line results are read instead of running the model again. Correlations are
Spearman's, with average ranks for ties (most lines have no error).
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from pero_training.augment.pixel import PixelAugmenter, model_input
from pero_training.config import PixelAugmentation, PixelOperation
from pero_training.data.batching import LineCollator
from pero_training.data.lmdb import LineDataset
from pero_training.evaluation.metrics import edit_counts
from pero_training.models.checkpoint import load_checkpoint
from pero_training.models.factory import build_recognizer

DATASET, CHECKPOINT, SHARPNESS, OUTPUT = sys.argv[1:5]


def op(value: float) -> PixelOperation:
    return PixelOperation(probability=1.0, range=(value, value))


CONDITIONS = {
    "none": {},
    "blur 0.7": {"blur": op(0.7)},
    "blur 1.0": {"blur": op(1.0)},
    "blur 1.5": {"blur": op(1.5)},
    "blur 2.0": {"blur": op(2.0)},
    "low resolution 0.5": {"low_resolution": op(0.5)},
    "low resolution 0.35": {"low_resolution": op(0.35)},
    "noise 0.05": {"noise": op(0.05)},
    "noise 0.1": {"noise": op(0.1)},
    "contrast 0.4": {"contrast": op(0.4)},
    "contrast 0.25": {"contrast": op(0.25)},
    "blur 1.0 + low resolution 0.5": {"blur": op(1.0), "low_resolution": op(0.5)},
    "blur 1.0 + noise 0.05": {"blur": op(1.0), "noise": op(0.05)},
    "contrast 0.4 + noise 0.05": {"contrast": op(0.4), "noise": op(0.05)},
    "blur 1.0 + contrast 0.4 + noise 0.05": {"blur": op(1.0), "contrast": op(0.4), "noise": op(0.05)},
}
LAPLACIAN = torch.tensor([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])[None, None]


def statistics(images: torch.Tensor, widths: torch.Tensor) -> list[tuple[float, float, float]]:
    """Per line: sharpness, contrast (98th - 2nd percentile) and a noise estimate (median of the absolute
    Laplacian response, scaled as for Gaussian noise)."""
    result = []
    for image, width in zip(images.float().mean(1), widths.tolist(), strict=True):
        gray = image[:, :width]
        low, high = torch.quantile(gray.flatten(), torch.tensor([0.02, 0.98], device=gray.device))
        contrast = max(float(high - low), 1 / 255)
        steps = (gray[:, 1:] - gray[:, :-1]).abs().flatten()
        response = torch.nn.functional.conv2d(gray[None, None], LAPLACIAN.to(gray.device))[0, 0].abs()
        noise = float(response.median()) / 0.6745 / 6.0 + 1e-4
        result.append((float(torch.quantile(steps, 0.98)) / contrast, contrast, noise))
    return result


def degrade() -> list[tuple[str, int, float, float, float, float, int, int]]:
    loaded = load_checkpoint(CHECKPOINT, "cuda")
    recognizer = build_recognizer(loaded.model.cuda().eval(), loaded.tokenizer, torch.bfloat16)
    with open(SHARPNESS, encoding="utf-8") as file:
        table = np.array(json.load(file))
    rng = np.random.default_rng(0)
    deciles = np.array_split(np.argsort(table[:, 1]), 10)
    picked = np.concatenate([rng.choice(decile, 400, replace=False) for decile in deciles])
    dataset, collate = LineDataset(DATASET), LineCollator(48)
    records = [dataset[int(sample)] for sample in table[picked, 0]]
    before = table[picked, 1]
    results: list[
        tuple[str, int, float, float, float, float, int, int]
    ] = []  # condition, line, sharpness before, sharpness, contrast, noise after, errors, length
    for name, operations in CONDITIONS.items():
        augmenter = PixelAugmenter(PixelAugmentation(**operations)) if operations else None
        for start in range(0, len(records), 64):
            part = records[start : start + 64]
            batch = model_input(collate(part), "cuda", augmenter)
            measured = statistics(batch.images, batch.context_widths())
            for k, (record, prediction, after) in enumerate(
                zip(part, recognizer(batch), measured, strict=True)
            ):
                counts = edit_counts(record.text, prediction.text)
                results.append((name, start + k, before[start + k], *after, counts.errors, len(record.text)))
    return results


if __name__ == "__main__":
    if Path(OUTPUT).exists():
        with open(OUTPUT, encoding="utf-8") as file:
            results = [tuple(result) for result in json.load(file)]
    else:
        results = degrade()
        with open(OUTPUT, "w", encoding="utf-8") as file:
            json.dump(results, file)
    before = np.array([r[2] for r in results if r[0] == "none"])

    limits = np.quantile(before, np.linspace(0, 1, 6))
    fifths = [(before >= low) & (before <= high) for low, high in itertools.pairwise(limits)]
    print("CER (%) by sharpness fifth of the line before degradation (1 = blurriest)")
    for name in CONDITIONS:
        rows = np.array([r[1:] for r in results if r[0] == name], dtype=float)
        cers = [100 * rows[fifth, 5].sum() / rows[fifth, 6].sum() for fifth in fifths]
        print(
            f"{name:38} "
            + " ".join(f"{value:5.1f}" for value in cers)
            + f" | median sharpness after {np.median(rows[:, 2]):.3f}"
        )
    rows = np.array([r[1:] for r in results], dtype=float)
    line_cer = rows[:, 5] / np.maximum(rows[:, 6], 1)
    snr = rows[:, 3] / rows[:, 4]
    for column, name in [
        (1, "sharpness before"),
        (2, "sharpness after"),
        (3, "contrast after"),
        (None, "contrast / noise after"),
    ]:
        values = snr if column is None else rows[:, column]
        correlation = spearmanr(values, line_cer).statistic
        print(f"Spearman correlation of line CER with {name}: {correlation:.2f}")
