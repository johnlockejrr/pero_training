"""Paired page bootstrap of the CER of evaluation runs on the same lines (``lines.jsonl`` of
``pero-training evaluate model``): the CER of each run with a 95% interval, and of its difference from the
first run. Usage: compare.py BASELINE_DIR OTHER_DIR..."""

import json
import sys
from pathlib import Path

import numpy as np


def load(directory: str) -> dict[str, tuple[int, int]]:
    lines = {}
    for text in (Path(directory) / "lines.jsonl").read_text().splitlines():
        record = json.loads(text)
        lines[record["line_id"]] = tuple(record["diplomatic"]["characters"])
    return lines


runs = [load(d) for d in sys.argv[1:]]
ids = sorted(runs[0])
assert all(sorted(run) == ids for run in runs), "the runs must cover the same lines"
pages = np.unique([line_id.split("/")[0] for line_id in ids], return_inverse=True)[1]
errors = np.array([[run[i][0] for i in ids] for run in runs], dtype=np.float64)
lengths = np.array([runs[0][i][1] for i in ids], dtype=np.float64)
page_errors = np.stack([np.bincount(pages, weights=e) for e in errors])
page_lengths = np.bincount(pages, weights=lengths)
rng = np.random.default_rng(0)
draws = rng.integers(0, len(page_lengths), (2000, len(page_lengths)))
counts = np.stack([np.bincount(d, minlength=len(page_lengths)) for d in draws])
cer = (counts @ page_errors.T) / (counts @ page_lengths)[:, None] * 100
print(f"{len(ids)} lines, {len(page_lengths)} pages")
for number, directory in enumerate(sys.argv[1:]):
    point = errors[number].sum() / lengths.sum() * 100
    low, high = np.percentile(cer[:, number], [2.5, 97.5])
    difference = cer[:, number] - cer[:, 0]
    d_low, d_high = np.percentile(difference, [2.5, 97.5])
    d_point = point - errors[0].sum() / lengths.sum() * 100
    print(
        f"{directory}: CER {point:.3f}% ({low:.3f}-{high:.3f}); "
        f"difference {d_point:+.3f} ({d_low:+.3f} to {d_high:+.3f})"
    )
