"""Per-line sharpness and contrast of a dataset against the CER of a trained model on it.

    python sharpness_and_cer.py DATASET LINES_JSONL OUTPUT_JSON

``LINES_JSONL``: ``lines.jsonl`` of ``pero-training evaluate model`` on ``DATASET``. Sharpness of a line (as
in the baselines report): the 98th percentile of the absolute difference of horizontal neighbours of its plain
crop, divided by its contrast. Contrast: the 98th minus the 2nd percentile of its grey values (0-255).
"""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pero_training.data.lmdb import LineDataset

DATASET, LINES, OUTPUT = sys.argv[1:4]


def measure(samples: list[int]) -> list[tuple[int, float, float]]:
    dataset = LineDataset(DATASET)
    result = []
    for sample in samples:
        image = dataset[sample].plain_image().astype(np.float32)
        gray = image.mean(axis=2) if image.ndim == 3 else image
        low, high = np.percentile(gray, [2, 98])
        contrast = float(high - low)
        sharpness = float(np.percentile(np.abs(np.diff(gray, axis=1)), 98) / max(contrast, 1))
        result.append((sample, sharpness, contrast))
    return result


def cer(mask: np.ndarray) -> float:
    return 100 * errors[mask].sum() / max(lengths[mask].sum(), 1)


if __name__ == "__main__":
    with open(LINES, encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    samples = [record["sample"] for record in records]
    with ProcessPoolExecutor(10) as pool:
        parts = pool.map(measure, [samples[i : i + 500] for i in range(0, len(samples), 500)])
        measured = {sample: (sharp, contrast) for part in parts for sample, sharp, contrast in part}
    rows = [
        (record["sample"], *measured[record["sample"]], *record["diplomatic"]["characters"])
        for record in records
    ]
    with open(OUTPUT, "w", encoding="utf-8") as file:
        json.dump(rows, file)
    table = np.array(rows, dtype=float)
    sharpness, contrast, errors, lengths = table[:, 1], table[:, 2], table[:, 3], table[:, 4]
    line_cer = errors / np.maximum(lengths, 1)
    print(f"{len(rows)} lines, CER {cer(np.ones(len(rows), bool)):.2f}%")
    print("Lines by sharpness | CER | lines with CER > 20%")
    limits = np.quantile(sharpness, np.linspace(0, 1, 11))
    for number, (low, high) in enumerate(itertools.pairwise(limits)):
        mask = (sharpness >= low) & (sharpness <= high)
        share = 100 * np.mean(line_cer[mask] > 0.2)
        print(f"decile {number + 1} ({low:.3f}-{high:.3f}) | {cer(mask):.2f}% | {share:.1f}%")
    print("Blurriest lines | n | CER | median line CER | lines with CER > 50%")
    limits = np.quantile(sharpness, [0, 0.005, 0.01, 0.02, 0.05, 0.1])
    for low, high in itertools.pairwise(limits):
        mask = (sharpness >= low) & (sharpness <= high)
        print(
            f"{low:.3f}-{high:.3f} | {mask.sum()} | {cer(mask):.1f}% | {100 * np.median(line_cer[mask]):.1f}%"
            f" | {100 * np.mean(line_cer[mask] > 0.5):.0f}%"
        )
    print("Contrast | n | CER")
    for low, high in [(0, 40), (40, 60), (60, 80), (80, 256)]:
        mask = (contrast >= low) & (contrast < high)
        print(f"{low}-{high} | {mask.sum()} | {cer(mask):.2f}%")
    bad = line_cer > 0.5
    sharp = (bad & (sharpness > 0.15)).sum()
    print(f"lines with CER > 50%: {bad.sum()}, of them with sharpness > 0.15: {sharp}")
