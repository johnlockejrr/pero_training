# Training throughput of the CTC baseline

**Date:** 2026-12-25 · **Issue:** [#8](https://github.com/michal-hradis/pero_training/issues/8) · **PR:** [#29](https://github.com/michal-hradis/pero_training/pull/29) ·
Backfilled on 2026-12-29 from the PR and the former `docs/training.md`.

## Question

What limits single-GPU training, and which optimizations are worth having?

## Setup

One RTX 4090, the PERO-size CTC baseline (17.1M parameters), BF16, Brno handwriting lines (48 px, mean width
about 450 px), no augmentation. The exact commands were not recorded.

## Results

| `max_samples` / `max_pixels` | Lines/s | Step | Peak allocated / reserved |
|---|---|---|---|
| 32 / 1.5M | 415 | 77 ms | 1.8 / 1.9 GB |
| 64 / 3M | 587 | 109 ms | 3.3 / 3.4 GB |
| 128 / 6M | 720 | 178 ms | 6.3 / 6.5 GB |

- At batch 32 the GPU is busy about 45% of the time; the rest is mostly CPU launches of cuDNN recurrent
  kernels.
- Packed sequences cost about 9% at batch 32. Device synchronizations take about 7% of a step's CPU time.
- Without `expandable_segments`, batch 64 reserves 7.8 GB for the same 3.3 GB allocated.
- With 6 workers, JPEG crops and handwriting augmentation, the data wait stays below 1%.
- `torch.compile` with dynamic shapes recompiled for many widths and gave non-finite gradients in most steps.

## Conclusion

Use large batches. Packed sequences stay, because they make a line's encoding independent of its batch.
`torch.compile` and activation checkpointing are not offered. Two-GPU training is unmeasured
([#30](https://github.com/michal-hradis/pero_training/issues/30)).
