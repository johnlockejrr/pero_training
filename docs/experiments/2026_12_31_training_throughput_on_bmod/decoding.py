"""Decoder-only greedy decoding with and without CUDA graphs: a 64-line batch, 100 tokens per line.

Random weights with the boundary token suppressed, so that every line runs all steps. Run from the repository
root: ``uv run --no-sync python docs/experiments/2026_12_31_training_throughput_on_bmod/decoding.py``.
"""

import time

import torch

from pero_training.config import load_config
from pero_training.contracts import VisualSequence
from pero_training.models import build_model
from pero_training.models.cached_decoding import CachedDecoderOnly
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary

config = load_config("configs/models/decoder_only_small.yaml")
tokenizer = CharTokenizer(Vocabulary([chr(c) for c in range(33, 233)]), LayoutKind.AUTOREGRESSIVE)
torch.manual_seed(0)
model = build_model(config.model, tokenizer).cuda().eval()
with torch.no_grad():
    model.output.bias[model.boundary] = -1e4
lines, steps, length = 64, 175, 100  # lines of 1,400 px at stride 8
memory = VisualSequence(torch.randn(lines, steps, model.dim, device="cuda"), torch.full((lines,), steps), 8)
for dtype in (torch.bfloat16, torch.float32):
    results = {}
    for graphs in (False, True):
        autocast = torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32)
        with torch.no_grad(), autocast:
            for _ in range(3):  # the last of three runs
                torch.cuda.synchronize()
                start = time.perf_counter()
                results[graphs] = CachedDecoderOnly(model, memory, length, graphs).run()
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
        print(f"{dtype} graphs={graphs}: {seconds * 1000:.0f} ms")
    same = sum(a.ids == b.ids for a, b in zip(results[False], results[True], strict=True))
    print(f"{dtype}: {same} of {lines} lines identical with and without graphs")
