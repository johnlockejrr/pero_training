"""CER of several `evaluate model` outputs on the same lines, with 95% bootstrap intervals over photos.

python compare.py lines=EVAL_DIR windows=EVAL_DIR [--difference lines:windows]
"""

import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("evaluations", nargs="+", metavar="NAME=DIR")
parser.add_argument("--difference", action="append", default=[], metavar="A:B")
args = parser.parse_args()

results = {}
for item in args.evaluations:
    name, _, directory = item.partition("=")
    with (Path(directory) / "lines.jsonl").open(encoding="utf-8") as lines:
        results[name] = {line["line_id"]: line["diplomatic"] for line in map(json.loads, lines)}
first = next(iter(results.values()))
ids = sorted(first)
assert all(set(result) == set(ids) for result in results.values()), "the evaluations have different lines"

photos, photo = np.unique([i.split("/")[0] for i in ids], return_inverse=True)
length = np.array([first[i]["characters"][1] for i in ids])
draws = np.random.default_rng(0).multinomial(len(photos), np.full(len(photos), 1 / len(photos)), size=2000)
drawn_length = draws @ np.bincount(photo, length)
errors = {name: np.array([r[i]["characters"][0] for i in ids]) for name, r in results.items()}


def interval(values: np.ndarray) -> str:
    low, high = np.quantile(100 * (draws @ np.bincount(photo, values)) / drawn_length, [0.025, 0.975])
    return f"{100 * values.sum() / length.sum():.2f} ({low:.2f} to {high:.2f})"


print(f"{len(ids)} lines, {len(photos)} photos, {length.sum()} characters")
for name, wrong in errors.items():
    exact = 100 * np.mean([results[name][i]["exact"] for i in ids])
    lost = int(((wrong >= 0.5 * length) & (length >= 10)).sum())
    print(f"{name}: CER {interval(wrong)}, exact {exact:.1f}%, CER >= 50% (10+ characters): {lost}")
for pair in args.difference:
    a, b = pair.split(":")
    print(f"{a} - {b}: {interval(errors[a] - errors[b])}")
