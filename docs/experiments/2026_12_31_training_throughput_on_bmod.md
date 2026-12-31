# Training throughput on B-MOD

**Date:** 2026-12-31 · **Issue:** #56 · **PR:** #61 · **Commit:** the pull request's head, against main at
`435e052`

## Question

Why does the GPU sit at 40–65% utilization while training, and how much faster can a step get without changing
what is trained? Decoder-only decoding should also get the CUDA graphs that encoder–decoder decoding already has.

## Setup

- RTX 4090, Ryzen 5 2600X (6 cores, 12 threads) on a machine shared with other jobs (load average 2–30 during the
  runs), PyTorch 2.14.1 with CUDA 13.0, BF16 autocast.
- B-MOD training lines (prepared as in the [baselines report](2026_12_29_bmod_ctc_and_encoder_decoder_baselines.md),
  with the [window alignments](2026_12_30_window_training_on_bmod.md)):
  - [windows.yaml](2026_12_31_training_throughput_on_bmod/windows.yaml): the 10.4M encoder–decoder with the
    auxiliary CTC loss, half of the batches windows of 3,072 px;
  - [ctc.yaml](2026_12_31_training_throughput_on_bmod/ctc.yaml): the default CTC model on whole lines.
- [bench.sh](2026_12_31_training_throughput_on_bmod/bench.sh) runs 300 steps and reports the median of the logged
  intervals after step 100. Main and this branch ran back to back with the same command (main from a checkout of
  `435e052` on `PYTHONPATH`), at 64 lines and 6 Mpx per batch and at 128 lines and 12 Mpx.
- Profiles: `torch.profiler` traces of `Trainer.fit` over 10 steps after 45, and `torch.cuda.set_sync_debug_mode`
  to find every point where the host waits for the GPU.

## Diagnosis

For the window configuration at 64 lines, a step took 196 ms of wall time, but the GPU was busy for only 98 ms.

- **The host waited for the GPU 20 times or more per step** (19 counted after the first fixes). Each wait empties the GPU's queue, so the GPU idles while
  the host prepares the next kernels. The causes:
  - Copies of small CPU tensors (context widths, lengths, targets, augmentation parameters) from ordinary memory.
    Such a copy waits until the GPU has finished everything queued before it.
  - The CTC loss received its lengths on the GPU, and PyTorch's CUDA implementation reads them on the host.
  - A training statistic was read with `.cpu()` inside the objective.
- **A fifth of the GPU time converted memory layouts.** cuDNN's convolutions run in NHWC (channels last); with
  NCHW tensors every convolution converted its input and output (about 19% of the kernel time).
- **Tokenizing the targets cost 72 µs per line** on the host (about 5 ms per batch). The cost came from building
  the span mapping of `NormalizedText`, which training targets do not need.

## Changes

| Change | Where |
|---|---|
| The backbone is kept channels-last on CUDA | `Trainer.__init__` |
| Small CPU tensors go to the GPU through pinned memory without blocking (`contracts.to_device`) | step, objectives, backbone, augmentation |
| Backbones also return the context lengths they compute on the CPU (`VisualSequence.host_lengths`); the CTC loss uses them | `contracts.py`, `models/` |
| Per-batch counts (feasible, excluded, tokens) stay on the GPU until the one read at the end of a step | `training/step.py` |
| Fused AdamW (one kernel for the whole update) | `Trainer.__init__` |
| `CharTokenizer.encode_ids`: target IDs without spans, 72 → 4.1 µs per line, identical IDs on 10,210 B-MOD texts | `text/tokenizer.py` |

None of these changes what is computed: channels-last changes only the memory layout, and the fused AdamW computes
the same update in one kernel.

## Results

| Model | Lines per batch | main lines/s | branch lines/s | Gain | Peak GPU memory |
|---|---|---|---|---|---|
| encoder–decoder, windows | 64 | 284 | 329 | +16% | 6.15 GB |
| encoder–decoder, windows | 128 | 326 | 391 | +20% | 12.2 GB |
| CTC, lines | 64 | 245 | 271 | +11% | 7.4 GB |
| CTC, lines | 128 | 310 | 356 | +15% | 14.4–14.7 GB |

The losses logged every 50 steps agree to the third decimal (for example 3.891 against 3.892 at step 300 for the
window model at 64 lines). The lines per second are lower than in the
[first throughput report](2026_12_25_training_throughput.md), which used Brno handwriting lines of about 450 px
without augmentation; printed B-MOD lines are longer, and these runs augment them.

Successive runs while the changes were added gave 288 → 310 (channels-last and deferred counts) → 309 (pinned
copies) → 329 (CTC lengths on the host) → 338 lines/s (fused AdamW) for the window model at 64 lines. Single runs
vary by about ±5 lines/s with the machine's load, so these steps are approximate.

### What still limits a step

With every change, the GPU is still idle for about half of a step at 64 lines (GPU utilization 60–70%). Training is
host-bound: Python and the autograd engine issue kernels more slowly than the GPU runs them on this CPU, which is
why larger batches help. The remaining waits are:

- the read at the end of the step (loss, counts, gradient norm), which decides whether to skip the update;
- PyTorch's CUDA CTC loss, which copies the lengths to the device itself;
- Kornia's motion blur, on batches where it is drawn.

A CUDA graph of the whole training step would remove the host from the loop. It needs fixed shapes, but batch
widths vary from batch to batch.

### Tried and not adopted

- **`torch.compile` of the backbone** (`dynamic=True`): the loss became NaN within 36 steps and the step was
  slower (111 against 93 ms for a model-only step at 64 × 1,400 px).
- **`torch.compile` of the encoder and decoder:** 93 → 87 ms per model-only step (+7%) after 100 s of compilation,
  with recompilations whenever the shapes leave the compiled range. Not worth it.
- **4 data loader workers instead of 8:** no change (313 against 309 lines/s); the loader waits about 4 ms per
  step.

## Decoder-only decoding

`CachedDecoderOnly` (`models/cached_decoding.py`) gives decoder-only models the fixed-shape decoding step of the
encoder–decoder's `CachedGreedyDecoder`. The two share the greedy bookkeeping, the CUDA graph capture and the
loop. The prefix and the boundary token run once per batch; each step then writes one token into a preallocated
cache and attends to all of it under a mask.

[decoding.py](2026_12_31_training_throughput_on_bmod/decoding.py) decodes 64 lines of 175 visual tokens for 100
steps with `configs/models/decoder_only_small.yaml` (random weights, boundary suppressed):

| Precision | Without graphs | With graphs | Speed-up |
|---|---|---|---|
| BF16 | 550 ms | 86 ms | 6.4× |
| FP32 | 499 ms | 128 ms | 3.9× |

Without graphs, the new decoder runs as fast as main's (523 ms in BF16 for the same batch), and both give the same
64 lines. A test compares the decoder with rerunning the whole sequence on CPU and CUDA, for lines that end at
different steps or at the limit.

## Conclusion

- The trainer now trains 11–20% more lines per second with unchanged results. On this machine it is still
  host-bound: use the largest batch that fits.
- New code in the training step should not read GPU values, and should copy CPU tensors with `to_device`.
- Decoder-only and encoder–decoder decoding now both replay their steps as CUDA graphs.
- Open: CUDA graphs on more than one GPU ([#30](https://github.com/michal-hradis/pero_training/issues/30)), and a
  measurement on a faster host (the RTX 6000 machines).
