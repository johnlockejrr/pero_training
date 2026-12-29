# Effect of crop margins on stored crops

**Date:** 2026-12-24 · **Issue:** [#18](https://github.com/michal-hradis/pero_training/issues/18) · **PR:** [#25](https://github.com/michal-hradis/pero_training/pull/25) ·
Backfilled on 2026-12-29 from the PR and the former `docs/data-preparation.md`.

## Question

Do stored margins change the line crop itself, and what do they cost in storage?

## Setup

Brno_HWR prepared twice at height 48 and JPEG quality 95: without margins, and with margins. The PR gives
`margin_vertical=0.25` and `margin_horizontal=0.125` as its example but does not say that this run used them.

## Results

- The same lines and index widths, and no validation problems.
- The centre of each crop with margins matches the crop without them up to JPEG noise: 1.3 grey levels on
  average, because the margins shift the 8×8 JPEG blocks. Uncompressed, the pixels are equal up to rare rounding
  differences of one grey level.
- The dataset grows from 55 MB to 71 MB (+29%).

## Conclusion

Margins do not change what a model sees without augmentation, so datasets meant for augmentation can store them.
