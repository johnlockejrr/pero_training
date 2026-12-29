# Accuracy of offline CTC alignment

**Date:** 2026-12-25 · **Issue:** [#19](https://github.com/michal-hradis/pero_training/issues/19) · **PR:** [#33](https://github.com/michal-hradis/pero_training/pull/33) ·
Backfilled on 2026-12-29 from the PR and the former `docs/alignment.md`.

## Question

Are CTC character positions accurate enough to cut windows inside lines?

## Setup

`data align` with the PERO universal CTC model (2025-03-19) and default limits, on one RTX 4090.

- **Synthetic:** 400 printed lines from `pero_training.testing.synthetic` (DejaVu Sans, 40 px high, Czech and
  ASCII words), where the ink extent of every unit is known.
- **Handwriting:** the Brno set, 4,415 lines held out for this model.

## Results

**Synthetic.** 399 lines aligned; in the other, the model did not read the leading `, .`.

- Every unit's ink centre lies inside its span.
- Interior boundaries are off by 1.5 px on average and at most 4.0 px for 95% of them (a tenth of the line
  height), with a bias of 0.8 px to the left.
- Up to 3.1 px of a unit's ink (95th percentile) lies in a neighbouring span.
- The edge margin covers the first and last unit's ink on 99.5% of the lines.

**Handwriting.** 4,232 lines aligned completely, 166 partially, 17 failed. Mean greedy CER 4.2%; 7.2 s in
total, about 620 lines/s, half of it the model and half the Viterbi.

- All 17 failures are `recognition_mismatch`. The inspected ones have transcriptions that miss a visible
  character or number, so rejecting them was right.
- The partial lines have 213 units outside the crop, 184 of them at the line end, mostly `.`, `“` and `,`. In the
  inspected ones the line polygon cuts the character off.

## Conclusion

Good enough for windows with a safety margin of about 0.1 line height; not glyph boxes. The quality limits
are a judgement from these two runs; [#34](https://github.com/michal-hradis/pero_training/issues/34) is to test them.
