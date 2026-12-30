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
52,091 validation lines from 1,888 photos. The small reference encoder–decoder with the auxiliary CTC loss and the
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
- Both runs shared one RTX PRO 6000 Blackwell Max-Q, in bf16.
- Evaluation used the last checkpoint, in bf16:
  - the whole validation set as single lines;
  - 2,000 validation windows (seed 0, 6,337 line parts), drawn from the 51,836 validation lines with alignments.

```bash
pero-training train -c windows.yaml --output runs/windows
pero-training evaluate model runs/windows/checkpoints/latest.pt bmod/valid --split valid --precision bf16 --output eval/windows-valid
pero-training evaluate windows runs/windows/checkpoints/latest.pt bmod/valid --alignments bmod/valid-alignments \
    --split valid --windows 2000 --precision bf16 --output eval/windows-windows
python compare.py lines=eval/lines-valid windows=eval/windows-valid --difference windows:lines
```

## Results

**Single lines** (52,091, 2,979,134 characters):

| Model | CER | WER | Exact lines | Lines of 10+ characters with CER ≥ 50% |
|---|---|---|---|---|
| Lines | 1.19% (1.03 to 1.35) | 3.49% | 83.7% | 38 |
| Windows | 1.22% (1.07 to 1.39) | 3.56% | 83.5% | 43 |

The paired difference is 0.03 points (0.01 to 0.06). Intervals are 95% bootstrap intervals over photos ([script](2026_12_30_window_training_on_bmod/compare.py)), and do not
cover the variation between training runs.

**Windows** (2,000 windows):

| Model | Window CER | CER without breaks | Line-count accuracy | Missing / extra breaks | CER of lines in windows | Exact windows |
|---|---|---|---|---|---|---|
| Lines | 33.1% | 32.6% | 0% | 4,337 / 0 | – | 0% |
| Windows | 0.96% | 0.96% | 99.95% | 1 / 0 | 0.97% | 73.8% |

- The lines-only model has no separator. It loses about a third of each window's text, not just the breaks.
- In the window model's output, every window but one has the right number of lines. The CER of those lines, each
  compared with its reference part, equals the window CER, so the breaks are placed where the lines end.
- Windows are read better than whole validation lines (0.96% against 1.22%), but the two sets differ. Window text
  comes only from lines with alignments and is cut next to confidently aligned characters, so it may be easier
  text.

**Training:** from step 6,000 on, the window model's line CER stays within 0.13 points of the lines model's,
although half of its batches are windows ([learning curves](2026_12_30_window_training_on_bmod/learning_curves.csv), validation on 5,000 lines and
500 windows). Its window CER follows its line CER (1.32% against 1.15% at step 20,000), and the line count was right
in at least 99% of validation windows from step 10,000 on.

## Conclusion

- **The encoder–decoder learns windows without a separate model.** It marks line breaks almost perfectly and reads
  windows as well as single lines.
- **The cost on single lines is small:** 0.03 CER points with half of the batches spent on windows. One seed cannot
  tell whether this is noise between runs.
- **A lines-only model cannot read windows**, so windowed inference needs window training.
- **Next:** windowed inference (long lines and consecutive lines of a page split into windows, then reconstructed per
  line) is the open part of #10. A larger model ([#11](https://github.com/michal-hradis/pero_training/issues/11))
  could be trained with windows from the start.
