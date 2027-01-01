# CTC screening with synthetic errors

**Date:** 2027-01-01 · **Issue:** [#67](https://github.com/michal-hradis/pero_training/issues/67) · **PR:**
[#68](https://github.com/michal-hradis/pero_training/pull/68)

## Question

Which settings of [screening](../alignment.md#screening) keep correct lines and find transcriptions that do not
match the image? Real labels of wrong transcriptions do not exist yet, so the errors are synthetic: known
corruptions of transcriptions that are assumed correct.

## Setup

[`calibrate.py`](2027_01_01_ctc_screening_with_synthetic_errors/calibrate.py) with the PERO universal CTC model
(2025-03-19) on one GPU, on the test or validation split of five public printed datasets: BNL, Austrian
newspapers, CATMuS Modern, GT4HistOCR and EHRI. From each, up to 1,000 random lines of at least four words are
corrupted, and up to 1,000 lines of one to three words are screened as they are (fewer where the split is
smaller).

```bash
python calibrate.py --model ocr_engine.json --dataset bnl=BNL_TEST ... --lines 1000 --output results.json
```

Each line of four or more words is screened as it is (`clean`) and with each corruption of its transcription.
Lines of one to three words are only screened as they are (`clean_short`).

| Corruption | Change | Handled when |
|---|---|---|
| `delete_inner`, `insert_inner`, `replace_inner` | a word inside the line left out, added, or replaced by another | dropped, or trimmed so that the changed text is left out |
| `cut_start`, `cut_end` | one or two words removed at an end: the image shows more than the text | dropped, or trimmed with the crop fitted to the kept text (below) |
| `extend_start`, `extend_end` | one or two random words added at an end | dropped, or trimmed without the added words and with the crop fitted to the kept text |
| `swap` | the transcription of another line | dropped |

**A crop fits the kept text** when it keeps the ink of every kept unit, up to 0.1 line height, and leaves out
the ink of every other unit of the clean text, up to 0.25 line height. The ink of a unit is its span in the
clean line's alignment.

A clean line counts as handled only when it is kept. So "handled" means both dropped and correctly trimmed,
and the two are reported separately below. The model runs once per batch: every variant is aligned against the
same output, and the sweep re-screens the stored alignments with every setting. The settings were chosen on
the same lines the results are reported for. The sweep has few settings, so the bias is small, but it is
there.

## Results

**Settings** (results of all corruptions together; clean: the worst dataset and the mean):

| window/min_bad/threshold | clean kept, min | clean kept, mean | short kept, min | short kept, mean | corruptions handled |
|---|---|---|---|---|---|
| 3/2/5.0 | 71.8% | 89.8% | 83.7% | 93.4% | 97.8% |
| 4/2/5.0 | 68.0% | 88.7% | 83.7% | 93.2% | 97.9% |
| 5/2/5.0 | 64.2% | 87.2% | 83.7% | 92.8% | 97.9% |
| 5/2/8.0 | 71.3% | 90.2% | 83.7% | 94.5% | 95.9% |
| 5/3/2.0 | 88.6% | 95.9% | 83.7% | 92.5% | 91.3% |
| 5/3/3.0 | 91.1% | 96.8% | 83.7% | 93.6% | 91.1% |
| **5/3/5.0** | **94.9%** | **98.0%** | **83.7%** | **95.2%** | **90.5%** |
| 5/3/8.0 | 97.0% | 98.8% | 84.8% | 96.1% | 87.5% |
| 6/3/5.0 | 92.6% | 97.3% | 83.7% | 95.0% | 90.7% |
| 8/4/3.0 | 98.2% | 98.9% | 83.7% | 93.5% | 81.4% |
| 8/4/5.0 | 98.5% | 99.4% | 83.7% | 95.1% | 80.5% |

With two bad characters in a window (`min_bad` 2), almost every corruption is handled, but a third of the clean
GT4HistOCR lines and a sixth of the Austrian newspaper lines are dropped. Single characters the model reads
differently are common enough to pair up, such as the long s transcribed as `ſ` and read as `s`. Three bad
characters separate the two.

**Default 5/3/5.0 by dataset** (share handled):

| | BNL | Austrian newspapers | CATMuS Modern | GT4HistOCR | EHRI |
|---|---|---|---|---|---|
| lines of 4+ words | 950 | 1,000 | 1,000 | 394 | 318 |
| lines of 1–3 words | 92 | 1,000 | 460 | 89 | 51 |
| clean | 98.4% | 99.0% | 98.8% | 94.9% | 99.1% |
| clean_short | 83.7% | 99.4% | 93.0% | 100% | 100% |
| delete_inner | 79.3% | 87.6% | 71.9% | 82.5% | 81.1% |
| insert_inner | 84.6% | 90.9% | 81.2% | 98.5% | 87.7% |
| replace_inner | 92.9% | 96.9% | 90.5% | 95.7% | 92.8% |
| cut_start | 91.6% | 95.9% | 84.3% | 83.2% | 88.4% |
| cut_end | 93.6% | 96.9% | 89.2% | 89.3% | 91.5% |
| extend_start | 92.6% | 95.6% | 87.1% | 90.8% | 91.2% |
| extend_end | 90.3% | 90.4% | 89.2% | 85.7% | 89.3% |
| swap | 100% | 100% | 100% | 100% | 100% |

**Wrong ends: trimmed or dropped** (all datasets, 3,643 lines each):

| Corruption | trimmed correctly | dropped | trimmed wrongly | kept |
|---|---|---|---|---|
| cut_start | 87.0% | 2.6% | 2.1% | 8.3% |
| cut_end | 86.3% | 6.4% | 0.7% | 6.6% |
| extend_start | 86.6% | 5.0% | 1.2% | 7.2% |
| extend_end | 82.2% | 7.2% | 3.3% | 7.3% |

A wrong end is trimmed in most cases and dropped in a few. A wrong trim, where the crop cuts into the kept text
or keeps ink the text lacks, is rare. The lines that are kept are almost all changes of one or two letters.

**By the number of changed letters** (all datasets; for `replace_inner`, the letters of the new word):

| Corruption | 1–2 letters | 3–4 letters | 5+ letters |
|---|---|---|---|
| delete_inner | 6% | 95% | 99% |
| insert_inner | 18% | 99% | 100% |
| replace_inner | 77% | 91% | 100% |
| cut_start | 3% | 93% | 98% |
| cut_end | 6% | 91% | 98% |
| extend_start | 4% | 98% | 99% |
| extend_end | 7% | 97% | 96% |

Almost every miss is a change of one or two letters, which cannot reach three bad characters. A replaced word
is found more often, because the replaced letters are bad as well.

**Clean lines that are not kept.**
- Lines of four or more words: most are dropped as `inner_error` (GT4HistOCR: 20 of 394), and 20 are trimmed.
  A trimmed line counts as a failure here, but the trim may remove a real error of the ground truth.
- Short lines are judged more strictly: a line shorter than the window needs proportionally fewer bad
  characters.
  - BNL keeps 84% of its short lines. Its misses are 10 trims and 5 drops, in 92 lines.
  - CATMuS Modern keeps 93%. Its misses are 20 `whole_line` drops and 8 `no_word_boundary` drops, in 460 lines.
  - The others keep 99–100%.

**An earlier design failed.** It marked bad *frames* (regret above a threshold, smoothed) and cut runs of them.
It kept only 30% of the clean Austrian newspaper lines and 11% of GT4HistOCR: every `ſ` read as `s` made a
short run, and the runs of a line added up. Counting bad *characters* in a window tolerates such isolated
differences.

**A first version of the crop cut was wrong.** It took the frames where the path placed removed text as ink.
With text the image lacks, it could therefore cut into the last kept letter. The first calibration did not show
this, because it did not check the crop of `extend_*`. The cut now uses only ink the model reads and keeps at
least 0.25 line height beyond the last kept emission. The crop check above is part of this calibration.

**On whole datasets** (the same model, the defaults and the first version of the cut, all lines and splits):
- GT4HistOCR drops 5.5% of 69,267 lines, almost all as `inner_error`, and trims 0.4%.
- BNL train drops 0.6% and trims 3.0%.
- CATMuS Modern train drops 1.9% and trims 0.2%.

## Conclusion

Use the defaults 5/3/5.0 for lines of four or more words:
- About 98% of such lines are kept.
- Missing, added or wrong words of three or more letters are handled in nine of ten cases or more, at the ends
  mostly by a correct trim.
- A wrong transcription is always found.
- Changes of one or two letters stay (a missing `a`, a number), and so do errors the model shares with the
  transcription.
- Short lines are dropped more often: up to one in six on BNL.

Synthetic corruptions are not real ones. Real errors are often near the line ends, and the drop rate on whole
datasets includes the model's own mistakes. Screening depends on how well the model reads a script, so:
- check the drop rate of each dataset;
- screen training splits only;
- calibrate again with a model trained on the target data, and with real labelled errors when they exist.
