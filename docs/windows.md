# Multi-line windows

`pero_training.data.windows` builds training samples that show several consecutive lines of a page
(#10). The lines, resized to the model's line height, are laid side by side in reading order with a gap
between neighbours; a **window** is a piece of this sequence at most `width` columns wide. It may start
and end inside a line. The label is the text of the shown pieces joined by a line separator (`\n`).

This is the data side only: the trainer does not use windows yet, and there is no config section for
them. A model that reads them also needs the separator in its vocabulary.

```python
dataset = LineDataset("data/train", alignments="data/train-alignments")  # docs/alignment.md
settings = WindowSettings(width=3072, gap=32, min_lines=2)
windows = PageWindows(dataset, settings, samples, seed=0, augment=RecordAugmenter(config.augmentation))
batch = WindowCollator(settings)([windows[n] for n in range(8)])  # a LineBatch
```

```bash
pero-training data window-preview data/train --alignments data/train-alignments --output windows.png
```

The preview shows every window with its label under it, piece by piece. Green edges are true line starts
and ends, red edges are cuts. The command also prints how many draws were rejected and why.

## The label is what the image shows

Text of a piece comes only from the line's alignment, never from proportional string lengths.

- **Cuts** are made only at the centre of a space between two words. The spans of the characters on both
  sides must end at least `edge_margin` (0.1) line heights away from the cut and have a confidence of at
  least `min_confidence` (0.5). So no character is shown partly, and the error of CTC positions (about
  0.1 line heights, see [alignment](alignment.md#measured-results)) stays inside the space. If the
  window's edge falls between two cuts, the piece ends at the last cut that fits, or starts at the first
  one after the start, and the window is padded on the right. A line without a cut that fits is left out.
- **Rejection.** Every shown line, also a whole one, must have an alignment that accounts for all its
  visible text (`Alignment.text_within`). Otherwise the window is rejected and another one is drawn:

  | Reason | Meaning |
  |---|---|
  | `no_alignment` | a shown line has no alignment, or a failed one |
  | `uncovered_text` | a shown line has text without a position that may be visible |
  | `too_few_lines` | fewer than `min_lines` pieces fit |

  Text that the aligner placed outside the crop (`outside_crop` units at the end of a line) is not
  visible and is left out of the label.
- **What this cannot detect** is a wrong transcription that the aligner accepted. `data align` tolerates a
  CER of 0.3 between the transcription and the model's reading (`--max-cer`), so a transcription that lacks
  a character shown in the image can pass, and the window inherits the error. A stricter limit at
  alignment excludes such lines, at the cost of lines the model merely misreads: of the lines measured
  below, 99.5% (Brno) and 78% (B-MOD) pass 0.3, and 86% and 67% pass 0.1. Choosing the limit is #34.

## Drawing windows

`PageWindows` picks lines by the index alone and reads only the records of one window. `windows[n]` is a
function of the seed and `n`: an endless map-style dataset that gives the same samples with any number of
loader workers.

- Only lines consecutive in `reading_order`, on one page and in one split, are combined. A line that is
  missing from the dataset or not selected separates its neighbours. The order is that of the annotation:
  where it does not follow the text (B-MOD lists lines in no consistent order), neither do the windows.
- Half of the windows start at a line start, the others at a random position.
- Augmentation runs on each line first and maps its spans along with the image; the window is cut
  afterwards. Slant pivots on the baseline and moves the tops of characters sideways by up to `max_slant`
  times their height above it (about 0.7 line heights), which can exceed the default `edge_margin`:
  raise the margin when augmenting with strong slant.

`Window.placement` keeps, for every piece, the source line, the crop columns, the raw-text range and the
position in the input ([contracts](design/contracts.md#samples-slices-context-and-padding)). That is
enough to map positions back to the lines and to the page. The image ends at `context_width`; the
collator pads to `width` with zeros, which models mask. The gap is black (`gap_value`), inside the
context, and so visible to the model.

## Checks on real lines

1,000 windows each from 4,415 Brno handwriting lines (width 2048) and 2,051 B-MOD validation lines (phone
photos of printed pages, width 3072), aligned with the PERO universal CTC model (2025-03-19). The same
model then read every piece on its own. If labels were wrong at the cuts, its errors would concentrate
there:

| | Brno | B-MOD |
|---|---|---|
| Rejected draws | 11% | 23% |
| CER of whole lines | 4.0% | 3.4% |
| CER of cut lines | 4.2% | 2.9% |
| Wrong first/last character at a cut | 3.4% | 2.3% |
| Wrong first/last character at a true line start or end | 8.8% | 16.7% |

Most B-MOD rejections come from blurred lines that failed the aligner's recognition check (22% of the
lines). Lines that the model cannot read are thus missing from windows; whole-line training still uses
them. The check shares its model with the alignment, so it shows that labels are consistent with the
image as this model reads it, not that the transcriptions are correct. The exact test is on rendered lines
with known ink positions (`tests/test_windows.py`): with boundary errors of up to 4 px at 40 px height,
every character is either completely in the image and in the label, or in neither.

Building took 2–3 ms per window in one process.
