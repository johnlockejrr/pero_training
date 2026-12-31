"""Greedy decoding of one batch of windows: full decoding (``greedy_generate``), the key/value cache, and the
cache with CUDA graphs; time and agreement with full decoding, in bf16 and fp32.

python benchmark.py CHECKPOINT DATASET [--windows 64]
"""

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from pero_training.augment import model_input
from pero_training.data.lmdb import LineDataset
from pero_training.data.windows import WindowCollator, WindowSettings
from pero_training.inference.windowed import WindowedSettings, page_groups, prepare_page
from pero_training.models import load_checkpoint
from pero_training.models.cached_decoding import CachedGreedyDecoder
from pero_training.models.encoder_decoder import greedy_generate

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("checkpoint")
parser.add_argument("dataset")
parser.add_argument("--windows", type=int, default=64)
args = parser.parse_args()

dataset = LineDataset(args.dataset)
loaded = load_checkpoint(args.checkpoint, "cuda")
model = loaded.model.eval()
settings = WindowedSettings()
windows = []
for group in page_groups(dataset, np.arange(len(dataset))):
    windows.extend(prepare_page([dataset[i] for i in group], settings).windows)
    if len(windows) >= args.windows:
        break
collator = WindowCollator(WindowSettings(width=settings.width, gap=settings.gap, line_height=48))
batch = model_input(collator(windows[: args.windows]), "cuda")
limit = model.config.decoder.max_length


def timed(run: Callable[[], Any]) -> tuple[Any, float]:
    torch.cuda.synchronize()
    begin = time.perf_counter()
    result = run()
    torch.cuda.synchronize()
    return result, time.perf_counter() - begin


def measure(name: str, memory: Any) -> None:
    """Time the three decoders on the encoded ``memory`` and compare their tokens with full decoding."""

    def cached(graphs: bool) -> Any:
        decoder = CachedGreedyDecoder(
            model.decoder, memory.features, memory.lengths, model.boundary, model.pad, limit, graphs
        )
        return decoder.run()

    methods: dict[str, Callable[[], Any]] = {
        "full": lambda: greedy_generate(model.decode, memory, model.boundary, model.pad, limit),
        "cache": lambda: cached(False),
        "cache + graphs": lambda: cached(True),
    }
    reference = None
    for method, run in methods.items():
        run()  # warm-up
        lines, seconds = min((timed(run) for _ in range(2)), key=lambda pair: pair[1])
        reference = reference or lines
        same = sum(a.ids == b.ids for a, b in zip(lines, reference, strict=True))
        longest = max(len(line.ids) for line in lines)
        print(f"{name} {method}: {seconds * 1000:.0f} ms, {same}/{len(lines)} as full, longest {longest}")


for name, dtype in (("bf16", torch.bfloat16), ("fp32", None)):
    autocast = torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None)
    with torch.no_grad(), autocast:
        measure(name, model.encode(batch.images, batch.context_widths().cuda()))
