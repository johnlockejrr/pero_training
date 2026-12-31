"""Paired photo bootstrap of the window CER of runs of ``evaluate windows`` on the same windows (same seed
and count): the CER of each run with a 95% interval, and of its difference from the first run.

python window_compare.py BASELINE=windows.jsonl OTHER=windows.jsonl ...
"""

import json
import sys

import numpy as np

names, runs = [], []
for item in sys.argv[1:]:
    name, _, path = item.partition("=")
    with open(path, encoding="utf-8") as lines:
        runs.append({w["number"]: w for w in map(json.loads, lines)})
    names.append(name)
numbers = sorted(runs[0])
assert all(sorted(run) == numbers for run in runs), "the runs must have the same windows"
ids = [runs[0][n]["sample_id"] for n in numbers]
assert all(run[n]["sample_id"] == runs[0][n]["sample_id"] for run in runs for n in numbers), (
    "different windows"
)
photo = np.unique([i.split("/")[0] for i in ids], return_inverse=True)[1]
errors = np.stack([np.bincount(photo, [run[n]["errors"] for n in numbers]) for run in runs])
characters = np.bincount(photo, [runs[0][n]["characters"] for n in numbers])
draws = np.random.default_rng(0).multinomial(
    len(characters), np.full(len(characters), 1 / len(characters)), 2000
)
cer = 100 * (draws @ errors.T) / (draws @ characters)[:, None]
point = 100 * errors.sum(axis=1) / characters.sum()
print(f"{len(numbers)} windows, {len(characters)} photos")
for index, name in enumerate(names):
    low, high = np.quantile(cer[:, index], [0.025, 0.975])
    d_low, d_high = np.quantile(cer[:, index] - cer[:, 0], [0.025, 0.975])
    print(
        f"{name}: CER {point[index]:.2f} ({low:.2f} to {high:.2f}); "
        f"difference {point[index] - point[0]:+.2f} ({d_low:+.2f} to {d_high:+.2f})"
    )
