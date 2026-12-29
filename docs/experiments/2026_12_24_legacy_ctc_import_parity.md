# Parity of imported PERO CTC weights

**Date:** 2026-12-24 · **Issue:** [#6](https://github.com/michal-hradis/pero_training/issues/6) · **PR:** [#28](https://github.com/michal-hradis/pero_training/pull/28) ·
Backfilled on 2026-12-29 from the PR.

## Question

Does our reimplementation of `VGG_LSTM_B64_L17_S4_CB4` compute the same as PERO's network?

## Setup

Training weights of PERO's `universal.ctc.2025-03-19` model, converted with `model import-legacy` and compared
with its exported TorchScript network on random 48 × 800 inputs. Accuracy on all 4,415 Brno_HWR lines, which
were held out for this model, on an RTX 4090.

## Results

- Maximum logit difference: 0.0.
- Brno_HWR: 4.41% CER and 19.1% WER in FP32, 4.40% CER in BF16, about 1,000 lines/s. After the review fixes
  to batch padding: 4.42% CER.
- PERO's own test log reports 5.64% CER on Brno_HWR.tst. The figures are not directly comparable: the crops
  differ and our CER collapses whitespace.

## Conclusion

The architecture is reproduced exactly, so imported models can be used for fine-tuning and as references.
