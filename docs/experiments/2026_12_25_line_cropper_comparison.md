# Our line cropper against PERO's

**Date:** 2026-12-25 · **Issue:** [#9](https://github.com/michal-hradis/pero_training/issues/9) · **PR:** [#31](https://github.com/michal-hradis/pero_training/pull/31) ·
Backfilled on 2026-12-29 from the PR and the former `docs/export.md`.

## Question

Does a model trained on our crops (`curved-arc@1`) work when PERO crops the page itself, and with which
page-parser settings?

## Setup

`benchmarks/compare_croppers.py` on the 41 validation pages of the Brno handwriting set: 705 lines with
`heights_v2` and a transcription, `LINE_HEIGHT 48`, `LINE_SCALE 1.15`. Transcripts come from the unmodified PERO
OCR 0.8.0 on the GPU; CER is diplomatic, NFC.

## Results

| | PERO, `INTERP 0` | PERO, `INTERP 2` | our crops |
|---|---|---|---|
| width difference from ours: mean / max | 19.5 / 695 px | 7.9 / 16 px (1.7%) | – |
| CER, PERO's universal model (trained on PERO crops) | 6.65% | 4.15% | 4.22% |
| CER, a model fine-tuned on our crops | 6.31% | 3.81% | 3.91% |

Resized to the same width, our crops and PERO's `INTERP 2` crops differ by 2.5–3 grey levels on average (spot
check), with no vertical offset.

Differences found in PERO's cropper:

- **Sampling density:** it takes `LINE_HEIGHT / scaled height` columns per page pixel, ours
  `(height − 1) / scaled height`, so its crops are about 2% wider at height 48.
- **`INTERP = 0`** (its default) interpolates the baseline with a cubic and breaks some lines. `INTERP = 2`, a
  quadratic fit, matches our crops.
- **Curved lines:** `get_crop_inputs` uses `(−d_y, d_x)` as the normal of the tangent `(d_x, −d_y)`, so curved
  lines are sheared by about twice the local angle. Ours stay upright.
- **Missing heights** are estimated from the polygon by different methods.

## Conclusion

Models transfer between the croppers when PERO uses `INTERP = 2`, which every export therefore records.
Pixel-exact parity is not a goal.
