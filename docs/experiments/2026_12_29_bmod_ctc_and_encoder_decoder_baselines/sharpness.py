"""CER per photo against the sharpness of its lines, on 400 random photos.

    python sharpness.py EVAL_DIR PAGE_XML_DIR IMAGES

Sharpness of a line: the 98th percentile of the absolute difference of horizontal neighbours, after scaling
the line to 48 px height and its contrast (2nd to 98th percentile) to 1. A photo has the median of its lines.
"""

import itertools
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

EVALUATION, PAGES, IMAGES = map(Path, sys.argv[1:])


def measure(photo: str) -> tuple[float, float]:
    """(median line height in px, median sharpness)"""
    image = cv2.imread(str(next(IMAGES.glob(photo + ".*"))), cv2.IMREAD_GRAYSCALE)
    heights, sharpness = [], []
    for points in re.findall(
        r'Coords points="([^"]+)"', (PAGES / f"{photo}.xml").read_text(encoding="utf-8")
    ):
        corners = np.array([[float(v) for v in point.split(",")] for point in points.split()])
        height = min(np.linalg.norm(corners[0] - corners[-1]), np.linalg.norm(corners[1] - corners[2]))
        heights.append(height)
        (x0, y0), (x1, y1) = np.maximum(corners.min(0), 0).astype(int), corners.max(0).astype(int)
        line = image[y0:y1, x0:x1].astype(np.float32)
        if line.size < 100:
            continue
        scale = 48 / max(height, 1)
        line = cv2.resize(line, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        low, high = np.percentile(line, [2, 98])
        sharpness.append(np.percentile(np.abs(np.diff(line, axis=1)), 98) / max(high - low, 1))
    return float(np.median(heights)), float(np.median(sharpness))


def ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    counts = defaultdict(lambda: np.zeros(2))
    for line in (EVALUATION / "lines.jsonl").open(encoding="utf-8"):
        record = json.loads(line)
        counts[record["line_id"].split("/")[0]] += record["diplomatic"]["characters"]
    all_cer = np.array([wrong / max(total, 1) for wrong, total in counts.values()])
    print("CER per photo, deciles (%):", (100 * np.quantile(all_cer, np.linspace(0, 1, 11))).round(1))
    photos = sorted(counts)
    random.Random(0).shuffle(photos)
    photos = photos[:400]
    with ProcessPoolExecutor(8) as pool:
        measured = np.array(list(pool.map(measure, photos, chunksize=4)))
    cer = np.array([counts[photo][0] / max(counts[photo][1], 1) for photo in photos])
    for name, values in zip(("line height", "sharpness"), measured.T, strict=True):
        print(f"{name}: Spearman correlation with CER {np.corrcoef(ranks(values), ranks(cer))[0, 1]:.2f}")
        limits = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
        for low, high in itertools.pairwise(limits):
            median = np.median(cer[(values >= low) & (values <= high)])
            print(f"  {low:.3f} to {high:.3f}: median CER {100 * median:.1f}%")
