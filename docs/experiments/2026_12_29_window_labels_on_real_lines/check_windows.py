"""Do window labels match the images? Reads every piece of 1,000 windows with a CTC model.

    python check_windows.py DATASET ALIGNMENTS CTC_CHECKPOINT WIDTH

Wrong labels at cuts would show as errors of the first or last character there.
"""

import sys
import time
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from pero_training.augment import model_input
from pero_training.contracts import LineRecord
from pero_training.data.batching import LineCollator
from pero_training.data.lmdb import LineDataset
from pero_training.data.windows import PageWindows, WindowSettings
from pero_training.models import CtcRecognizer, load_checkpoint

dataset, alignments, checkpoint, width = sys.argv[1:]
windows = PageWindows(LineDataset(dataset, alignments=alignments), WindowSettings(width=int(width)))
started = time.time()
draws = [windows.draw(n) for n in range(1000)]
print(f"{1000 / (time.time() - started):.0f} windows/s in one process")
rejected = Counter(reason for draw in draws for reason in draw.rejected)
print(f"rejected {rejected.total() / (1000 + rejected.total()):.1%} of the draws: {dict(rejected)}")

pieces = {}  # (text, columns) -> image, text, cut at the start, cut at the end; repeated pieces count once
for draw in draws:
    window = draw.window
    for piece, text in zip(window.placement.slices, window.text.split("\n"), strict=True):
        image = window.image[:, round(piece.input_start) : round(piece.input_end)]
        key = (text, image.shape[1])
        pieces.setdefault(key, (image, text, not piece.starts_line, not piece.ends_line))
ordered = sorted(pieces.values(), key=lambda piece: piece[0].shape[1])

loaded = load_checkpoint(checkpoint, "cuda")
recognize = CtcRecognizer(loaded.model, loaded.tokenizer, torch.bfloat16)
collate = LineCollator(48)
errors = defaultdict(lambda: np.zeros(3, int))  # pieces or edges, errors, characters or edges
for start in range(0, len(ordered), 32):
    chunk = ordered[start : start + 32]
    records = [LineRecord(str(i), np.ascontiguousarray(p[0]), p[1]) for i, p in enumerate(chunk)]
    results = recognize(model_input(collate(records), "cuda"))
    for (_, text, cut_start, cut_end), result in zip(chunk, results, strict=True):
        label, read = unicodedata.normalize("NFC", text).strip(), result.text.strip()
        kind = "cut lines" if cut_start or cut_end else "whole lines"
        errors[kind] += (1, Levenshtein.distance(label, read), len(label))
        for side, cut in ((0, cut_start), (-1, cut_end)):
            wrong = not read or read[side] != label[side]
            errors["edge at a cut" if cut else "edge at a line end"] += (1, wrong, 1)
for kind, (count, wrong, total) in errors.items():
    print(f"{kind}: {count}, error rate {wrong / total:.1%}")
