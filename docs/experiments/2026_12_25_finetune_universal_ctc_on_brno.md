# Fine-tuning PERO's universal CTC model on Brno handwriting

**Date:** 2026-12-25 · **Issue:** [#8](https://github.com/michal-hradis/pero_training/issues/8) · **PR:** [#29](https://github.com/michal-hradis/pero_training/pull/29) ·
Backfilled on 2026-12-29 from the PR.

## Question

Does the trainer improve a good existing model on real data, end to end?

## Setup

`train --init` from the [imported](2026_12_24_legacy_ctc_import_parity.md) universal CTC model
(2025-03-19) on the Brno_HWR training split (3,710 lines), `handwriting` augmentation, BF16, 1,500 steps, one
RTX 4090, about 3 minutes. The full config was not recorded.

## Results

| | Validation CER | Validation WER |
|---|---|---|
| universal model | 4.34% | 18.8% |
| after 1,500 steps | 3.76% | 16.6% |

No steps were skipped and no lines excluded. `evaluate model` on the saved `best.pt` reproduces the in-training
validation exactly.

## Conclusion

The training path works on real data. The gain comes from a small set of one style and says nothing about
other handwriting.
