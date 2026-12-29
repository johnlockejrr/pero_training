# Training the small encoder–decoder from scratch

**Date:** 2026-12-25 · **Issue:** [#11](https://github.com/michal-hradis/pero_training/issues/11) · **PR:** [#32](https://github.com/michal-hradis/pero_training/pull/32) ·
Backfilled on 2026-12-29 from the PR and the former `docs/models.md` and `docs/export.md`.

## Question

Can the reference encoder–decoder learn to read, and does its export transcribe as native inference does?

## Setup

`configs/models/encoder_decoder_small.yaml` (10.0M parameters), RTX 4090, two runs from scratch. The commands
and data settings were not recorded.

- Rendered random strings, where text cannot be memorized: 3,000 steps.
- Brno handwriting, 3,710 training lines: 12,000 steps.

## Results

| Training data | CER | PERO OCR 0.8.0 against native inference |
|---|---|---|
| rendered strings | 1.52% on 300 unseen lines (`native` and `pero-0.8.0`) | 0 lines differ, on GPU and CPU |
| Brno handwriting | about 89% on both training and validation lines | 0 of 705 validation lines differ, on GPU and CPU |

On Brno the model writes fluent text of the training transcriptions, largely independent of the image.

## Conclusion

- The pipeline can learn visual recognition, and the export is exact.
- **The cause of the handwriting failure is open.** Little data and a decoder that relies on its language model
  are hypotheses, not findings.
- Next, in [#11](https://github.com/michal-hradis/pero_training/issues/11): track teacher-forced loss and greedy training-set CER during training, shuffle
  images under unchanged targets, train on much more real data, add an auxiliary CTC loss on the encoder, and
  initialize from a trained CTC model.
