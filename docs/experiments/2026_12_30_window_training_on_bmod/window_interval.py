"""Window CER of `windows.jsonl` files with 95% bootstrap intervals over photos.

python window_interval.py NAME=windows.jsonl [NAME=windows.jsonl ...]
"""

import argparse
import json

import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("files", nargs="+", metavar="NAME=FILE")
parser.add_argument("--dataset", default="valid", help="dataset name in front of validation line IDs")
args = parser.parse_args()

dataset = args.dataset
for item in args.files:
    name, _, path = item.partition("=")
    with open(path, encoding="utf-8") as lines:
        windows = [json.loads(line) for line in lines]
    # The photo is the line ID's first part; validation IDs carry the dataset name in front.
    ids = [w["sample_id"].removeprefix(f"{dataset}/") for w in windows]
    photos, photo = np.unique([i.split("/")[0] for i in ids], return_inverse=True)
    errors = np.bincount(photo, [w["errors"] for w in windows])
    characters = np.bincount(photo, [w["characters"] for w in windows])
    draws = np.random.default_rng(0).multinomial(
        len(photos), np.full(len(photos), 1 / len(photos)), size=2000
    )
    low, high = np.quantile(100 * (draws @ errors) / (draws @ characters), [0.025, 0.975])
    cer = 100 * errors.sum() / characters.sum()
    print(f"{name}: {len(windows)} windows, {len(photos)} photos, CER {cer:.2f} ({low:.2f} to {high:.2f})")
