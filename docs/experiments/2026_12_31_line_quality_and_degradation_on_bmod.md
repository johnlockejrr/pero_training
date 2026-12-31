# Line quality and degradation on B-MOD

**Date:** 2026-12-31 · **Issue:** [#62](https://github.com/michal-hradis/pero_training/issues/62) · **PR:**
#63 · **Commit:** main at `e9f61c1` (the scripts use only code that existed there)

## Question

Some B-MOD lines look unreadable at a glance: should such lines be filtered out of training? And can
augmentation be controlled so that combined operations do not turn a weak line into an image that no longer
shows its text, either by adapting the strength to the line or by checking the result after augmentation?

## Setup

- The 52,091 B-MOD validation lines (48 px), prepared as in the
  [baselines report](2026_12_29_bmod_ctc_and_encoder_decoder_baselines.md).
- The lines-only model of the [window training report](2026_12_30_window_training_on_bmod.md) (the base of the
  [fine-tuning comparison](2026_12_31_line_to_window_finetuning_on_bmod.md)): the 10.4M encoder–decoder with
  auxiliary CTC, trained for 20,000 steps with the `printed` preset; 1.19% CER here, read with
  `pero-training evaluate model --precision bf16`.
- [sharpness_and_cer.py](2026_12_31_line_quality_and_degradation_on_bmod/sharpness_and_cer.py): sharpness (as in
  the baselines report) and contrast (98th minus 2nd percentile of the grey values) of every line, against its
  CER.
- [degradations.py](2026_12_31_line_quality_and_degradation_on_bmod/degradations.py): 400 random lines from each
  sharpness decile, read after fixed degradations of the pixel augmenter (one or more operations at probability
  1), with image statistics measured after the degradation.

## Results

### Blurred lines are hard, not unreadable

| Lines by sharpness | CER | Lines with CER > 20% |
|---|---|---|
| decile 1 (blurriest) | 6.14% | 10.4% |
| decile 2 | 2.40% | 3.4% |
| decile 3 | 1.13% | 0.8% |
| deciles 4–10 | 0.15–0.75% | 0.0–0.5% |

Even the blurriest 0.5% (261 lines) have a median line CER of 16.7%, and only 1% of them are more than half
wrong. On the whole set, 37 lines have a CER above 50%; 8 of them are sharp, which points to transcription
errors rather than image quality. Contrast separates difficulty as well: lines with a contrast below 40/255 have
9.8% CER, those above 80/255 have 0.23%.

### Which degradations matter

CER (%) by the sharpness fifth of the line before degradation:

| Degradation | 1 (blurriest) | 2 | 3 | 4 | 5 (sharpest) |
|---|---|---|---|---|---|
| none | 4.5 | 0.9 | 0.4 | 0.4 | 0.2 |
| blur σ 2.0 px | 4.7 | 1.0 | 0.5 | 0.5 | 0.2 |
| low resolution ×0.35 | 4.8 | 1.0 | 0.5 | 0.5 | 0.2 |
| noise σ 0.05 | 6.7 | 1.3 | 0.5 | 0.6 | 0.2 |
| noise σ 0.1 | 13.7 | 3.8 | 1.3 | 1.1 | 0.4 |
| contrast ×0.4 | 7.1 | 1.4 | 0.7 | 0.7 | 0.3 |
| contrast ×0.25 | 14.9 | 3.4 | 1.4 | 1.2 | 0.4 |
| contrast ×0.4 + noise σ 0.05 | 18.1 | 5.6 | 1.9 | 1.6 | 0.5 |
| blur σ 1 + contrast ×0.4 + noise σ 0.05 | 19.5 | 6.4 | 2.2 | 1.7 | 0.6 |

The full table, with weaker blur and the other combinations, is printed by the script.

### Statistics after augmentation do not predict errors

Spearman correlation of a line's CER, over all degraded versions:

| Measured | Correlation |
|---|---|
| sharpness before degradation | −0.33 |
| sharpness after | −0.24 |
| contrast after | −0.10 |
| contrast / estimated noise after | +0.14 (wrong sign) |

Noise raises the measured sharpness (median 0.21 → 0.47 at σ 0.1) while reading gets worse. The noise estimate
(median of the absolute Laplacian response) is dominated by blur and compression: it is tiny on clean lines, so
the ratio is meaningless.

## Conclusion

- **Do not filter B-MOD by sharpness.** Blurred photographs are hard examples that the model mostly reads.
  Lines that fail completely are rare, and partly transcription errors; a model-based check (the CER of a trained
  model, as the [alignment](../alignment.md) reports give it) suits them better than an image statistic.
- **Blur and low resolution are safe at the strengths of the presets and well beyond**, even on blurred lines.
  Contrast loss and noise interact with line quality: they hurt weak lines several times more than sharp ones.
  If strength is adapted to the line, it should be for these operations (and for binarization and stroke
  thinning, which also remove ink), based on the line's contrast and sharpness measured *before* augmentation.
- **A filter on image statistics after augmentation would not work**: it would keep noisy, unreadable versions and
  reject harmless blurred ones. Whether adapting strength helps training at all is open in #62; it needs short
  training runs and a degraded validation set.
- This model was trained with the `printed` preset (contrast ≥ ×0.75, noise ≤ 0.03); a model trained with
  stronger degradation may tolerate more.
