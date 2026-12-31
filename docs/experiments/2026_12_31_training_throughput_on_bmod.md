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

- **The host waited for the GPU 20 times or more per step** (19 counted after the first fixes). Each wait empties
  the GPU's queue, so the GPU idles while the host prepares the next kernels. The causes:
  - Copies of small CPU tensors (context widths, lengths, targets, augmentation parameters) from ordinary memory.
    Such a copy waits until the GPU has finished everything queued before it.
  - The CTC loss received its lengths on the GPU, and PyTorch's CUDA implementation reads them on the host.
  - The recurrent encoder of the CTC model packs its sequences by lengths it read from the GPU, and with
    `enforce_sorted=False` PyTorch's packing copies its sort indices to the GPU from pageable memory: 16 waits
    per step with the default 3 scales and final layer (found by the review of this PR).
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
| Backbones also return the context lengths they compute on the CPU (`VisualSequence.host_lengths`); the CTC loss and the recurrent encoder use them | `contracts.py`, `models/` |
| The recurrent encoder sorts by length itself and packs with `enforce_sorted=True` | `models/sequence.py` |
| Per-batch counts (feasible, excluded, tokens) stay on the GPU until the one read at the end of a step | `training/step.py` |
| Fused AdamW (one kernel for the whole update) | `Trainer.__init__` |
| `CharTokenizer.encode_ids`: target IDs without spans, 72 → 4.1 µs per line, identical IDs on 10,210 B-MOD texts | `text/tokenizer.py` |

None of these changes what is computed: channels-last changes only the memory layout, and the fused AdamW computes
the same update in one kernel. A run resumed on another kind of device gets the AdamW variant of that device, with
its moments in the memory layout of their parameters (`adapt_optimizer_state`, tested): a fused kernel ignores
strides and would otherwise apply channels-last moments to the wrong weights.

## Results

Three alternating main/branch pairs per row, medians (the gain of each pair in brackets):

| Model | Lines per batch | main lines/s | branch lines/s | Gain | Peak GPU memory |
|---|---|---|---|---|---|
| encoder–decoder, windows | 64 | 286 | 328 | +15% (+12, +15, +20) | 6.2 GB |
| encoder–decoder, windows | 128 | 327 | 393 | +20% (+20, +20, +19) | 12.2 GB |
| CTC, lines | 64 | 246 | 294 | +20% (+20, +19, +19) | 7.4–7.5 GB |
| CTC, lines | 128 | 312 | 377 | +21% (+21, +21, +21) | 14.4–14.7 GB |

Before the recurrent encoder's fix the CTC rows gained only 11% and 14%.

The losses logged every 50 steps agree within 0.002 (window model at 64 lines: 3.891 against 3.892 at step 300;
CTC at 64 lines: 3.510 against 3.508 at step 150). These 300 steps lie inside the 1,000-step warm-up, so that
the results do not change follows mainly from the code: the changes alter memory layouts, where values are kept and
the order of some sums, not what is computed.

The lines per second are lower than in the [first throughput report](2026_12_25_training_throughput.md), which used Brno handwriting lines of about 450 px
without augmentation; printed B-MOD lines are longer, and these runs augment them.

Each change was not measured separately: single runs while the changes were added (288 → 310 → 309 → 329 → 338
lines/s) vary as much as the steps between them. A single branch run gives 321–337 lines/s for the window model at
64 lines with the load average between 2 and 30.

### What still limits a step

With every change, the GPU is still idle for about half of a step at 64 lines (GPU utilization 60–70%). Training is
host-bound: Python and the autograd engine issue kernels more slowly than the GPU runs them on this CPU, which is
why larger batches help. The remaining waits are:

- the read at the end of the step (loss, counts, gradient norm), which decides whether to skip the update;
- PyTorch's CUDA CTC loss, which copies the lengths to the device itself (5 waits per step);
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

`CachedDecoderOnly` (`models/cached_decoding.py`) gives decoder-only models the decoding of the encoder–decoder's
`CachedGreedyDecoder`; the two share the greedy bookkeeping, the CUDA graph capture and the loop. The prefix and
the boundary token run once per batch, then each step writes one token into a preallocated cache. With a graph, a
step attends to the whole cache under a mask (fixed shapes) and the end of all lines is checked every 8 steps.
Without a graph (CPU, `hf.py`, `graphs=False`), it attends only to the filled slots and checks after every step,
as main's decoder did.

[decoding.py](2026_12_31_training_throughput_on_bmod/decoding.py) decodes 64 lines of 175 visual tokens with
`configs/models/decoder_only_small.yaml` at the default limit of 512 tokens. The weights are random; the bias of
the boundary token sets where lines end. Main's `generate` (from `435e052`) gave the same lines as the new decoder
without graphs in every case.

| Lines | Precision | main | Without graphs | With graphs | Speed-up over main |
|---|---|---|---|---|---|
| varied lengths (median 16, longest 86 tokens) | BF16 | 452 ms | 453 ms | 95 ms | 4.8× |
| all run to the limit (512 tokens) | BF16 | 2,604 ms | 2,627 ms | 412 ms | 6.3× |
| all run to the limit | FP32 | 2,283 ms | 2,334 ms | 830 ms | 2.8× |
| all end at the first token | BF16 | 12 ms | 11 ms | 34 ms | 0.35× |

- A batch decodes as many steps as its longest line, so the varied-lengths row is the case of real pages. Its
  4.8× is lower than the 6.3× of full-length lines because capturing costs the same for a short batch.
- Capturing the graph costs about 20 ms per batch, which is what the last row shows. A batch of lines without
  visual tokens skips the capture.
- On the CPU (16 lines, FP32), the new decoder takes 1,049 ms against main's 1,025 ms for varied lengths, and
  7,408 against 7,443 ms at the limit.
- An earlier version attended to the whole cache without graphs too, and was 1.5× slower than main on the CPU; the
  review of this PR caught it.

A test compares the decoder with rerunning the whole sequence on CPU and CUDA, for lines that end at different
steps or at the limit, and for a limit of one token.

## Conclusion

- The trainer now trains 15–21% more lines per second; what it computes is unchanged. On this machine it is still
  host-bound: use the largest batch that fits.
- New code in the training step should not read GPU values, and should copy CPU tensors with `to_device`.
- Decoder-only and encoder–decoder decoding now both replay their steps as CUDA graphs.
- Open: CUDA graphs on more than one GPU ([#30](https://github.com/michal-hradis/pero_training/issues/30)), and a
  measurement on a faster host (the RTX 6000 machines).
