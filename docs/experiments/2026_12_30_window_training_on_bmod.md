# Training on multi-line windows on B-MOD

**Date:** 2026-12-30 · **Issue:** [#44](https://github.com/michal-hradis/pero_training/issues/44) (part of
[#10](https://github.com/michal-hradis/pero_training/issues/10)) · **PR:** [#45](https://github.com/michal-hradis/pero_training/pull/45)
(code), [#52](https://github.com/michal-hradis/pero_training/pull/52) · **Commit:** `63c45f5`

## Question

Can the encoder–decoder learn to read [windows](../windows.md) of several lines side by side and mark each line
break, and what does it cost on ordinary single lines? A model that does both can be trained with windows by
default; a model that loses line accuracy needs a smaller window fraction or more steps.

## Setup

The B-MOD export of 2026-12-30: 403,744 training lines (402,679 with alignments, from which windows are drawn) and
52,091 validation lines from 1,888 photos. Unlike the export of the [B-MOD baselines](2026_12_29_bmod_ctc_and_encoder_decoder_baselines.md)
(388,018 and 50,342 lines), it includes the 15,726 training and 1,749 validation lines that the earlier PAGE XML
copy left out. The small reference encoder–decoder with the auxiliary CTC loss and the
settings of the [auxiliary CTC report](2026_12_29_auxiliary_ctc_loss.md): 20,000 steps, lines per batch up to 64,
`printed` augmentation, one seed.

| | Lines | Windows |
|---|---|---|
| Config | [lines.yaml](2026_12_30_window_training_on_bmod/lines.yaml) | [windows.yaml](2026_12_30_window_training_on_bmod/windows.yaml) |
| Batches | all of lines | half of lines, half of windows (`windows.fraction: 0.5`) |
| Vocabulary | 511 characters | the same and the line separator `\n` |
| Parameters | 10,422,593 | 10,423,875 |

- A window is 3072 px wide (64 line heights) with lines of the same photo side by side, separated by 32 px gaps;
  each window batch holds 40 windows (`max_pixels`).
- Window cuts lie next to characters aligned with confidence of at least 0.5, at least 0.1 line height away
  from them ([window labels](2026_12_29_window_labels_on_real_lines.md)).
- **Alignments** (`pero-training data align`, `max_cer` 0.3, `max_unsupported` 0.1, `min_confidence` 0): CTC
  forced alignment with the CTC baseline of the [B-MOD baselines](2026_12_29_bmod_ctc_and_encoder_decoder_baselines.md)
  (17.1M parameters, 1.09% validation CER), trained on the B-MOD training lines of the earlier export. That explains
  the coverage: 99.7% of training lines and 99.5% of validation lines are aligned (failures: recognition CER above
  the limit), against 78% with the universal PERO model in the
  [window label report](2026_12_29_window_labels_on_real_lines.md). The training-line alignments come from a model
  that was trained on most of those lines.
- Both runs shared one RTX PRO 6000 Blackwell Max-Q, in bf16, at the same time. Training steps took 1.00 h (lines)
  and 1.12 h (windows) in total, without validation.
- **Equal steps, not equal data:** a window batch holds 40 × 3,072 px, more text than a line batch of at most 64
  lines. Over its 20,000 steps the window run processed 96M target characters, the lines run 71M (35% more).
- Evaluation used the last checkpoint, in bf16:
  - the whole validation set as single lines;
  - 2,000 validation windows (seed 0, 6,337 line parts), drawn from the 51,836 validation lines with alignments.

```bash
pero-training train -c windows.yaml --output runs/windows
pero-training evaluate model runs/windows/checkpoints/latest.pt bmod/valid --split valid --precision bf16 --output eval/windows-valid
pero-training evaluate windows runs/windows/checkpoints/latest.pt bmod/valid --alignments bmod/valid-alignments \
    --split valid --windows 2000 --precision bf16 --output eval/windows-windows
python compare.py lines=eval/lines-valid windows=eval/windows-valid --difference windows:lines
python window_interval.py lines=eval/lines-windows/windows.jsonl windows=eval/windows-windows/windows.jsonl
```

## Results

**Single lines** (52,091, 2,979,134 characters):

| Model | CER | WER | Exact lines | Lines of 10+ characters with CER ≥ 50% |
|---|---|---|---|---|
| Lines | 1.19% (1.03 to 1.35) | 3.49% | 83.7% | 38 |
| Windows | 1.22% (1.07 to 1.39) | 3.56% | 83.5% | 43 |

The paired difference is 0.03 points (0.01 to 0.06). Intervals are 95% bootstrap intervals over photos ([script](2026_12_30_window_training_on_bmod/compare.py)), and do not
cover the variation between training runs.

**Windows** (2,000 windows from 1,062 photos; window CER with 95% bootstrap intervals over photos,
[script](2026_12_30_window_training_on_bmod/window_interval.py)):

| Model | Window CER | CER without breaks | Line-count accuracy | Missing / extra breaks | CER of lines in windows | Exact windows |
|---|---|---|---|---|---|---|
| Lines | 33.1% (32.1 to 34.1) | 32.6% | 0% | 4,337 / 0 | – | 0% |
| Windows | 0.96% (0.79 to 1.15) | 0.96% | 99.95% | 1 / 0 | 0.97% | 73.8% |

- The lines-only model has no separator. It loses about a third of each window's text, not just the breaks.
- In the window model's output, every window but one has the right number of lines. The CER of those lines, each
  compared with its reference part, equals the window CER, so the breaks are placed where the lines end.
- **Window and line CER are not comparable.** Window text comes only from aligned lines and is cut next to
  confidently aligned characters, so it is different, and probably easier, text than the whole validation lines.
  The window CER is also uncertain: the 500 validation windows of the same checkpoint (another seed) give 1.32%
  (0.99 to 1.69), the 2,000 evaluation windows 0.96% (0.79 to 1.15). The intervals overlap, so the gap fits the
  sampling of the windows. Whether windows are read as well as single lines was not tested; it would need the same
  pieces read as single lines.

**Training:** from step 6,000 on, the window model's line CER stays within 0.13 points of the lines model's,
although half of its batches are windows ([learning curves](2026_12_30_window_training_on_bmod/learning_curves.csv), validation on 5,000 lines and
500 windows). Its window CER follows its line CER (1.32% against 1.15% at step 20,000), and the line count was right
in at least 99% of validation windows from step 10,000 on.

## Conclusion

- **The encoder–decoder learns windows without a separate model.** It marks line breaks almost perfectly and reads
  windows at about 1% CER.
- **The cost on single lines is small:** 0.03 CER points with half of the batches spent on windows, at equal steps.
  The window run processed 35% more text in those steps, so at equal compute the cost could differ. One seed cannot
  tell whether this is noise between runs.
- **A lines-only model cannot read windows**, so windowed inference needs window training.
- **Next:** windowed inference (long lines and consecutive lines of a page split into windows, then reconstructed per
  line) is the open part of #10. A larger model ([#11](https://github.com/michal-hradis/pero_training/issues/11))
  could be trained with windows from the start.

## Correction (2026-12-31)

The window validation during training ran with dropout on: `Trainer.validate` restored training mode before it
(fixed in [#57](https://github.com/michal-hradis/pero_training/pull/57)). The 1.32% of the 500 validation windows
and the window curve in [learning_curves.csv](2026_12_30_window_training_on_bmod/learning_curves.csv) are therefore
too high. The gap to the 0.96% of `evaluate windows` comes from that, not from the sampling of the windows. Line
validation and `evaluate windows` were not affected. For a fine-tuned model in the
[fine-tuning report](2026_12_31_line_to_window_finetuning_on_bmod.md), validation with dropout gave 1.79% against
1.12% for `evaluate windows`.
