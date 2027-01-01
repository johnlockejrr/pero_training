# CTC screening with synthetic errors

**Date:** 2027-01-01 · **Issue:** [#67](https://github.com/michal-hradis/pero_training/issues/67) · **PR:** #67's
pull request · **Commit:** the screening code of that pull request

## Question

Which settings of [screening](../alignment.md#screening) keep correct lines and find transcriptions that do not
match the image? Real labels of wrong transcriptions do not exist yet, so the errors are synthetic: known
corruptions of transcriptions that are assumed correct.

## Setup

[`calibrate.py`](2027_01_01_ctc_screening_with_synthetic_errors/calibrate.py) with the PERO universal CTC model
(2025-03-19) on one GPU, on 1,000 random lines of each of five public printed datasets (test or validation
splits, fewer where the split is smaller): BNL, Austrian newspapers, CATMuS Modern, GT4HistOCR and EHRI.

```bash
python calibrate.py --model ocr_engine.json --dataset bnl=BNL_TEST ... --lines 1000 --output results.json
```

Each line is screened as it is (`clean`) and with each corruption of its transcription:

| Corruption | Change | Handled when |
|---|---|---|
| `delete_inner`, `insert_inner`, `replace_inner` | a word inside the line left out, added, or replaced by another | dropped, or trimmed so that the changed text is left out |
| `cut_start`, `cut_end` | 1–3 words removed at an end: the image shows more than the text | trimmed with the crop cut within 0.25 line height of where the removed words' ink begins or ends, or dropped |
| `extend_start`, `extend_end` | 1–3 random words added at an end | trimmed without the added words, or dropped |
| `swap` | the transcription of another line | dropped |

A clean line counts as handled only when it is kept. The model runs once per batch; every variant is aligned
against the same output, and the sweep re-screens the stored alignments with every setting.

## Results

**Settings** (results of all corruptions together; clean: the worst dataset and the mean):

| window/min_bad/threshold | clean kept, min | clean kept, mean | corruptions found |
|---|---|---|---|
| 3/2/5.0 | 71.8% | 89.8% | 98.6% |
| 4/2/5.0 | 68.0% | 88.7% | 98.6% |
| 5/2/5.0 | 64.2% | 87.2% | 98.7% |
| 5/2/8.0 | 71.3% | 90.2% | 96.9% |
| 5/3/2.0 | 88.6% | 95.9% | 92.6% |
| 5/3/3.0 | 91.1% | 96.8% | 92.4% |
| **5/3/5.0** | **94.9%** | **98.0%** | **91.9%** |
| 5/3/8.0 | 97.0% | 98.8% | 89.1% |
| 6/3/5.0 | 92.6% | 97.3% | 92.0% |
| 8/4/3.0 | 98.2% | 98.9% | 82.6% |
| 8/4/5.0 | 98.5% | 99.4% | 81.9% |

Two bad characters in a window (`min_bad` 2) find almost everything but drop a third of the clean GT4HistOCR
lines and a sixth of the Austrian newspapers: single characters the model reads differently, such as the long
s transcribed as `ſ` and read as `s`, are common enough to pair up. Three bad characters separate the two.

**Default 5/3/5.0 by dataset** (share handled):

| | BNL | Austrian newspapers | CATMuS Modern | GT4HistOCR | EHRI |
|---|---|---|---|---|---|
| lines | 950 | 1,000 | 1,000 | 394 | 318 |
| clean | 98.4% | 99.0% | 98.8% | 94.9% | 99.1% |
| delete_inner | 81.3% | 89.6% | 75.2% | 79.2% | 77.4% |
| insert_inner | 84.4% | 90.7% | 82.1% | 99.2% | 85.8% |
| replace_inner | 94.2% | 95.8% | 91.9% | 94.2% | 97.2% |
| cut_start | 92.9% | 95.5% | 86.8% | 93.6% | 89.6% |
| cut_end | 94.3% | 96.9% | 90.2% | 90.3% | 90.3% |
| extend_start | 90.3% | 97.0% | 91.4% | 98.0% | 92.1% |
| extend_end | 92.4% | 97.0% | 92.2% | 97.7% | 93.1% |
| swap | 100% | 100% | 99.9% | 100% | 100% |

**By the number of changed letters** (all datasets):

| Corruption | 1–2 letters | 3–4 letters | 5+ letters |
|---|---|---|---|
| delete_inner | 6% | 95% | 100% |
| insert_inner | 15% | 99% | 100% |
| replace_inner | 79% | 92% | 100% |
| cut_start | 2% | 96% | 100% |
| cut_end | 7% | 91% | 99% |
| extend_start | 6% | 100% | 100% |
| extend_end | 16% | 100% | 100% |

Almost every miss is a change of one or two letters, which cannot reach three bad characters. Of the clean lines
that were not kept, most are dropped as `inner_error` (GT4HistOCR: 20 of 394); 20 of them are trimmed, which
counts as a failure here but may remove real errors of the ground truth.

**An earlier design failed.** Marking bad *frames* (regret above a threshold, smoothed) and cutting runs of them
kept only 30% of the clean Austrian newspaper lines and 11% of GT4HistOCR: every `ſ` read as `s` made a short run,
and the runs of a line added up. Counting bad *characters* in a window tolerates such isolated differences.

**On whole datasets** (the same model and defaults, all lines): GT4HistOCR drops 5.5% of 69,267 lines (almost
all `inner_error`) and trims 0.4%; BNL train drops 0.6% and trims 3.0%; CATMuS Modern train drops 1.9% and trims
0.2%.

## Conclusion

Defaults 5/3/5.0: about 98% of the lines of these datasets are kept, and missing, added or wrong words of three
or more letters are found in nine of ten cases or more. A wrong transcription is always found. Changes of one
or two letters (a missing `a`, a number) stay, and so do errors the model shares with the transcription.

Synthetic corruptions are not real ones: real errors are often near the line ends, and the drop rate on whole
datasets includes the model's own mistakes. Screening depends on how well the model reads a script: check
the drop rate of each dataset, and calibrate again with a model trained on the target data and with real
labelled errors when they exist.
