"""Training step, peak memory and greedy decoding of the two reference presets, with random weights.

python benchmark.py --tokens 250

64 lines of 1024 x 48 px (128 visual tokens at stride 8), bf16 autocast, CUDA.
"""

import argparse
import time
from collections.abc import Callable

import torch

from pero_training.config import load_config
from pero_training.models import DecoderOnlyModel, build_model, greedy_generate
from pero_training.text.tokenizer import CharTokenizer, LayoutKind
from pero_training.text.vocabulary import Vocabulary

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--tokens", type=int, default=250, help="text tokens per line (training and decoding)")
args = parser.parse_args()
lines, width, length = 64, 1024, args.tokens
tokenizer = CharTokenizer(Vocabulary([chr(0x100 + i) for i in range(511)]), LayoutKind.AUTOREGRESSIVE)
torch.backends.cuda.matmul.allow_tf32 = True


def timed(function: Callable[[], object], repeats: int) -> float:
    function()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(repeats):
        function()
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) / repeats


def measure(name: str) -> str:
    torch.manual_seed(0)
    model = build_model(load_config(f"configs/models/{name}.yaml").model, tokenizer).cuda()
    images = torch.rand(lines, 3, 48, width, device="cuda")
    widths = torch.full((lines,), width, device="cuda")
    tokens = torch.randint(0, 511, (lines, length + 1), device="cuda")
    optimizer = torch.optim.AdamW(model.parameters())

    def step() -> None:
        with torch.autocast("cuda", torch.bfloat16):
            output = model(images, widths, tokens)
        output.logits.float().mean().backward()
        optimizer.step()
        optimizer.zero_grad()

    model.train()
    torch.cuda.reset_peak_memory_stats()
    seconds = timed(step, 10)
    memory = torch.cuda.max_memory_allocated() / 2**30
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        encoded = model.encode(images, widths)
        rerun = timed(lambda: greedy_generate(model.decode, encoded, model.boundary, model.pad, length), 2)
        cached = (
            timed(lambda: model.generate(encoded, length), 2) if isinstance(model, DecoderOnlyModel) else None
        )
    return (
        f"{name}: train step {1000 * seconds:.0f} ms ({lines / seconds:.0f} lines/s), peak {memory:.1f} GiB; "
        f"{length}-token decoding of {lines} lines: rerun {1000 * rerun:.0f} ms"
        + (f", KV cache {1000 * cached:.0f} ms" if cached else "")
    )


for preset in ("encoder_decoder_small", "decoder_only_small"):
    print(measure(preset))
