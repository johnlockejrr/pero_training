"""Calibration of the CTC screening with synthetic transcription errors.

Each sampled line is screened with its own text and with eight corrupted texts (the image stays the
same): a word deleted, inserted or replaced inside the line, words removed from or added to either end,
and the text of another line. The model runs once per batch; all variants are aligned to its output.
Screening inputs are kept, so every setting of the sweep reuses them.

    uv run python docs/experiments/2027_01_01_ctc_screening_with_synthetic_errors/calibrate.py \\
        --model ocr_engine.json --dataset NAME=PATH[:SPLIT] ... --lines 1000 --output results.json

``results.json`` holds, per dataset, corruption and setting, the numbers of kept, trimmed and dropped
lines and of lines handled correctly (see ``handled``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from pero_training.alignment.ctc import CtcAligner
from pero_training.alignment.frames import load_frames
from pero_training.alignment.screen import ScreenInput, ScreenSettings, Verdict, no_path
from pero_training.alignment.viterbi import forced_align
from pero_training.augment.pixel import model_input
from pero_training.data.batching import BatchLimits, DynamicBatchSampler, LineCollator
from pero_training.data.lmdb import LineDataset

KINDS = (
    "clean",
    "delete_inner",
    "insert_inner",
    "replace_inner",
    "cut_start",
    "cut_end",
    "extend_start",
    "extend_end",
    "swap",
)
WINDOWS = ((3, 2), (4, 2), (5, 2), (5, 3), (6, 3), (8, 4))  # (window, min_bad)
THRESHOLDS = (1.5, 2.0, 3.0, 5.0, 8.0)


DEFAULT = "5/3/5.0"


@dataclass
class Variant:
    """A text of a line and where it differs from the image: ``bad`` is the raw-text range that the image
    lacks (a point for a deletion: start == end), ``cut`` the crop x range the text lacks, ``letters``
    the number of letters changed."""

    kind: str
    text: str
    bad: tuple[int, int] | None = None
    cut: tuple[float, float] | None = None
    letters: int = 0


def corrupt(kind: str, words: list[str], donor: list[str], other: str, rng: random.Random) -> Variant | None:
    """The ``kind`` variant of a line of ``words`` (None if the line is too short for it); ``donor``
    supplies words from other lines, ``other`` is the text of another line."""
    n = len(words)

    def join(parts: list[str]) -> str:
        return " ".join(parts)

    if kind == "clean":
        return Variant(kind, join(words))
    if kind == "swap":
        return Variant(kind, other, (0, len(other)))
    if kind == "delete_inner":
        if n < 3:
            return None
        i = rng.randrange(1, n - 1)
        point = len(join(words[:i]))
        return Variant(kind, join(words[:i] + words[i + 1 :]), (point, point), letters=len(words[i]))
    if kind in ("insert_inner", "replace_inner"):
        if n < 3:
            return None
        i = rng.randrange(1, n - 1)
        word = rng.choice(donor)
        while word == words[i] and len(set(donor)) > 1:
            word = rng.choice(donor)
        rest = words[i:] if kind == "insert_inner" else words[i + 1 :]
        start = len(join(words[:i])) + 1
        return Variant(kind, join([*words[:i], word, *rest]), (start, start + len(word)), letters=len(word))
    k = rng.choice((1, 2))
    if kind == "extend_end":
        extra = rng.sample(donor, k)
        text = join(words + extra)
        return Variant(kind, text, (len(join(words)) + 1, len(text)), letters=len("".join(extra)))
    if kind == "extend_start":
        extra = rng.sample(donor, k)
        return Variant(kind, join(extra + words), (0, len(join(extra))), letters=len("".join(extra)))
    if n < k + 2:
        return None
    if kind == "cut_end":
        return Variant(kind, join(words[:-k]), letters=len("".join(words[-k:])))
    if kind == "cut_start":
        return Variant(kind, join(words[k:]), letters=len("".join(words[:k])))
    raise ValueError(kind)


def handled(variant: Variant, verdict: str, text_range: Any, x_range: Any, tolerance: float) -> bool:
    """A corrupted line is handled when it is dropped, or trimmed so that the kept text excludes what the
    image lacks (text corruptions) or the kept crop excludes the text the transcription lacks (cuts,
    within ``tolerance`` pixels). A clean line is handled when it is kept."""
    if variant.kind == "clean":
        return verdict == Verdict.KEEP
    if verdict == Verdict.DROP:
        return True
    if verdict == Verdict.KEEP or variant.kind == "swap":
        return False
    if variant.bad is not None:
        a, b = text_range
        start, end = variant.bad
        if start == end:
            return not a < start < b
        return b <= start or a >= end
    assert variant.cut is not None
    x0, x1 = x_range
    if variant.kind == "cut_end":
        return x1 <= variant.cut[0] + tolerance
    return x0 >= variant.cut[1] - tolerance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", action="append", required=True, help="NAME=PATH[:SPLIT]")
    parser.add_argument("--lines", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = load_frames(args.model, device)
    aligner = CtcAligner(frames.characters, frames.normalization, frames.line_height, frames.provenance)
    collate = LineCollator(frames.line_height, frames.channel_order)  # type: ignore[arg-type]
    limits = BatchLimits(line_height=frames.line_height, max_samples=64, max_pixels=3_000_000)
    results: dict[str, Any] = {}
    for spec in args.dataset:
        name, location = spec.split("=", 1)
        path, _, split = location.partition(":")
        dataset = LineDataset(path)
        rng = random.Random(f"{args.seed}-{name}")
        candidates = np.arange(len(dataset))
        if split:
            candidates = candidates[dataset.index["split"] == dataset.splits.index(split)]
        order = candidates.tolist()
        rng.shuffle(order)
        samples = []
        for i in order:  # lines of at least four words
            if len(dataset.metadata(i)["text"].split()) >= 4:
                samples.append(i)
                if len(samples) == args.lines:
                    break
        samples.sort()
        texts = {i: " ".join(dataset.metadata(i)["text"].split()) for i in samples}
        donor = [w for t in texts.values() for w in t.split() if len(w) >= 2]
        inputs: dict[str, list[tuple[Variant, ScreenInput | None, int]]] = defaultdict(list)
        sampler = DynamicBatchSampler(dataset.index, np.array(samples), limits, shuffle=False)
        for batch_samples in sampler.batches():
            records = [dataset[int(i)] for i in batch_samples]
            batch = model_input(collate(records), device)
            with torch.inference_mode():
                output = frames(batch)
                log_probs = output.log_probs()
                clean = aligner.align(output, [texts[int(i)] for i in batch_samples], batch.placements)
                variants: dict[str, list[Variant | None]] = {}
                for kind in KINDS:
                    row = []
                    for i, line in zip(batch_samples, clean, strict=True):
                        words = texts[int(i)].split()
                        other = texts[rng.choice([j for j in samples if j != i])]
                        variant = corrupt(kind, words, donor, other, rng)
                        if variant is not None and kind in ("cut_start", "cut_end"):
                            variant = with_cut(variant, words, texts[int(i)], line.alignment.spans)
                        row.append(variant)
                    variants[kind] = row
                for kind, row in variants.items():
                    chosen = [n for n, v in enumerate(row) if v is not None]
                    if not chosen:
                        continue
                    sub = [row[n] for n in chosen]
                    line_texts = [v.text for v in sub]  # type: ignore[union-attr]
                    units = [aligner.units(t) for t in line_texts]
                    targets = [[label for unit in u for label in unit.labels] for u in units]
                    lp = log_probs[chosen]
                    lengths = output.lengths[chosen]
                    paths = forced_align(lp, lengths, targets, aligner.blank)
                    placements = [batch.placements[n] for n in chosen]
                    sub_output = type(output)(
                        output.logits[chosen], lengths, output.stride, output.offset, lengths.cpu()
                    )
                    screens = aligner.screen_inputs(
                        sub_output, lp, line_texts, units, targets, paths, placements
                    )
                    for n, variant, screen in zip(chosen, sub, screens, strict=True):
                        inputs[kind].append((variant, screen, int(batch_samples[n])))  # type: ignore[arg-type]
        tolerance = 0.25 * frames.line_height
        table: dict[str, Any] = {}
        for kind, items in inputs.items():
            table[kind] = {}
            for window, min_bad in WINDOWS:
                for threshold in THRESHOLDS:
                    settings = ScreenSettings(threshold=threshold, window=window, min_bad=min_bad)
                    counts = {"lines": 0, "keep": 0, "trim": 0, "drop": 0, "handled": 0}
                    for variant, screen, _ in items:
                        s = no_path() if screen is None else screen.screen(settings)
                        counts["lines"] += 1
                        counts[s.verdict] += 1
                        counts["handled"] += handled(variant, s.verdict, s.text_range, s.x_range, tolerance)
                    table[kind][f"{window}/{min_bad}/{threshold}"] = counts
        # At the default setting: handled corruptions by the number of changed letters, and the clean
        # lines that are not kept (for a visual check).
        settings = ScreenSettings()
        by_letters: dict[str, dict[str, list[int]]] = {}
        flagged = []
        for kind, items in inputs.items():
            buckets: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for variant, screen, sample in items:
                s = no_path() if screen is None else screen.screen(settings)
                ok = handled(variant, s.verdict, s.text_range, s.x_range, tolerance)
                if kind == "clean":
                    if not ok:
                        flagged.append({"sample": sample, "verdict": s.verdict, "reason": s.reason})
                    continue
                bucket = "1-2" if variant.letters <= 2 else "3-4" if variant.letters <= 4 else "5+"
                buckets[bucket][0] += ok
                buckets[bucket][1] += 1
            by_letters[kind] = dict(buckets)
        table["by_letters"] = by_letters
        table["flagged_clean"] = flagged
        results[name] = table
        print(name, {k: table[k][DEFAULT] for k in inputs}, flush=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump({"windows": WINDOWS, "thresholds": THRESHOLDS, "results": results}, handle, indent=1)


def with_cut(variant: Variant, words: list[str], text: str, spans: Any) -> Variant | None:
    """A cut variant with the crop x range of the removed words, from the clean text's alignment."""
    kept = variant.text
    if variant.kind == "cut_end":
        start = len(kept)  # raw position in the clean text where the removed part begins
        inside = [s for s in spans if s.text_start >= start and not text[s.text_start : s.text_end].isspace()]
        if not inside:
            return None
        return dataclasses.replace(variant, cut=(min(s.x_start for s in inside), float("inf")))
    removed = len(text) - len(kept)
    inside = [s for s in spans if s.text_end <= removed and not text[s.text_start : s.text_end].isspace()]
    if not inside:
        return None
    return dataclasses.replace(variant, cut=(float("-inf"), max(s.x_end for s in inside)))


if __name__ == "__main__":
    main()
