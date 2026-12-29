# Labels of multi-line windows on real lines

**Date:** 2026-12-29 · **Issue:** [#40](https://github.com/michal-hradis/pero_training/issues/40) · **PR:** [#43](https://github.com/michal-hradis/pero_training/pull/43) · **Commit:** the code of this PR

## Question

Windows cut lines at positions from CTC alignments, which are approximate. Do the labels still match the images, and
how many windows are rejected?

## Setup

| | Brno handwriting | B-MOD validation (phone photos of printed pages) |
|---|---|---|
| Lines | 4,415 | 2,051 from 80 photos |
| Window width | 2048 | 3072 |

- Lines aligned with the PERO universal CTC model (2025-03-19) and the default limits of `data align`.
- 1,000 windows each with the default `WindowSettings`. The same model then read every piece on its own. Wrong labels at
  cuts would show as errors of the first or last character there.
- Script: [check_windows.py](2026_12_29_window_labels_on_real_lines/check_windows.py)

```bash
pero-training data align brno --model universal.pt --output brno-alignments
python check_windows.py brno brno-alignments universal.pt 2048
```

## Results

| | Brno | B-MOD |
|---|---|---|
| Rejected draws | 11% | 23% |
| … because fewer than 2 lines fit | 106 | 32 |
| … because a line has no alignment | 15 | 263 |
| CER of whole lines | 4.0% | 3.4% |
| CER of cut lines | 4.2% | 2.9% |
| Wrong first or last character at a cut | 3.4% | 2.3% |
| Wrong first or last character at a true line start or end | 8.8% | 16.7% |

- **The check at cuts is the easier one.** Cuts are made only next to characters that this model read with a confidence of
  at least 0.5, while line ends include every character. So the lower error at cuts is partly selection.
- Building took 2 to 3 ms per window in one process.
- Most B-MOD rejections come from blurred lines that failed the recognition check of the alignment (22% of the
  lines). On Brno the lines are aligned, but often fewer than 2 pieces fit into the 2048 columns between safe cuts.
- **Wrong transcriptions can pass.** One inspected Brno window lacks a quotation mark and a letter that the image
  shows, because the transcription does. The aligner accepts a CER of up to 0.3 (`--max-cer`):

| Lines that pass | Brno | B-MOD |
|---|---|---|
| `--max-cer 0.3` (default) | 99.5% | 78% |
| `--max-cer 0.1` | 86% | 67% |

## Conclusion

- Cuts add no visible label errors, where the model is confident enough to cut.
- The check uses the model that made the alignments. It shows that labels agree with the image as this model reads
  it, not that transcriptions are right. The exact test is on rendered lines with known ink positions, in
  `tests/test_windows.py`.
- Lines the model cannot read are missing from windows, so window training sees fewer blurred lines than whole-line
  training.
- The choice of `--max-cer` is open: [#34](https://github.com/michal-hradis/pero_training/issues/34). Training on windows is
  [#10](https://github.com/michal-hradis/pero_training/issues/10).
