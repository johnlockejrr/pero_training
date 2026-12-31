"""Decoder-only greedy decoding with and without CUDA graphs, on batches of 64 lines of 175 visual tokens.

Random weights of ``configs/models/decoder_only_small.yaml``; the bias of the boundary token sets where lines
end. Scenarios: realistic lengths at the default limit, every line running to the limit, and only empty lines.
Run from the repository root::

    uv run --no-sync python docs/experiments/2026_12_31_training_throughput_on_bmod/decoding.py [MAIN]

``MAIN``: optionally a copy of main's ``decoder_only.py`` from before this change, to time its ``generate``
(``git show 435e052:src/pero_training/models/decoder_only.py > main_decoder_only.py``).
"""

import importlib.util
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

import torch

from pero_training.config import load_config
from pero_training.contracts import VisualSequence
from pero_training.models import build_model
from pero_training.models.cached_decoding import CachedDecoderOnly
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary

main_generate: Any = None
if len(sys.argv) > 1:
    spec = importlib.util.spec_from_file_location("main_decoder_only", sys.argv[1])
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main_generate = module.DecoderOnlyModel

config = load_config("configs/models/decoder_only_small.yaml")
tokenizer = CharTokenizer(Vocabulary([chr(c) for c in range(33, 233)]), LayoutKind.AUTOREGRESSIVE)
lines, steps = 64, 175  # lines of 1,400 px at stride 8


def timed(run: Callable[[], Any]) -> tuple[Any, float]:
    """The result and the best time of three runs."""
    best = float("inf")
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = run()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return result, best


def scenario(name: str, bias: float, limit: int) -> None:
    torch.manual_seed(0)
    model = build_model(config.model, tokenizer).cuda().eval()
    if main_generate is not None:
        model._attend = main_generate._attend  # type: ignore[method-assign]
    with torch.no_grad():
        model.output.bias[model.boundary] += bias
    memory = VisualSequence(
        torch.randn(lines, steps, model.dim, device="cuda"), torch.full((lines,), steps), 8
    )
    for dtype in (torch.bfloat16, torch.float32):
        times = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            plain, times["no graphs"] = timed(lambda: CachedDecoderOnly(model, memory, limit, False).run())
            graphs, times["graphs"] = timed(lambda: CachedDecoderOnly(model, memory, limit, True).run())
            if main_generate is not None:
                main, times["main"] = timed(lambda: main_generate.generate(model, memory, limit))
                assert [a.ids for a in main] == [b.ids for b in plain]
        lengths = [len(line.ids) for line in plain]
        same = sum(a.ids == b.ids for a, b in zip(plain, graphs, strict=True))
        print(
            f"{name}, {str(dtype)[6:]}: lengths median {statistics.median(lengths):.0f}, max {max(lengths)}; "
            + ", ".join(f"{key} {value * 1000:.0f} ms" for key, value in times.items())
            + f"; {same} of {lines} lines identical with and without graphs"
        )


# Lines that end at varied lengths (in BF16 up to 86 tokens) at the default limit; every line running to the
# limit; every line ending at once.
for arguments in [("realistic", 0.7, 512), ("to the limit", -1e4, 512), ("ending at once", 3.0, 512)]:
    scenario(*arguments)
