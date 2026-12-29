# Multi-line windows

`pero_training.data.windows` builds samples that show several consecutive lines of a page. The lines, resized to
the model's line height, are laid side by side in reading order; a **window** is a piece of this sequence at most
`width` columns wide, and may start and end inside a line. Its label is the text of the shown pieces, joined by `\n`.

The trainer does not use windows ([#10](https://github.com/michal-hradis/pero_training/issues/10)). A model that reads
them needs the separator in its vocabulary.

```python
dataset = LineDataset("data/train", alignments="data/train-alignments")
settings = WindowSettings(width=3072, gap=32, min_lines=2)
windows = PageWindows(dataset, settings, seed=0, augment=RecordAugmenter(config.augmentation))
batch = WindowCollator(settings)([windows[n] for n in range(8)])  # a LineBatch
```

```bash
pero-training data window-preview data/train --alignments data/train-alignments --output windows.png
```

The preview shows windows with their labels, true line ends in green and cuts in red, and prints why draws were
rejected. Lines need [alignments](alignment.md).

## Labels match the image

Text comes only from alignments, never from proportional string lengths.

- **Cuts** are made only at the centre of a space between two words, at least `edge_margin` (0.1) line heights from the
  spans on both sides, whose confidence must be at least `min_confidence` (0.5). A piece ends at the last
  such cut that fits, and the window is padded on the right.
- **Rejection:** another window is drawn if a shown line, even a whole one, has

  | Reason | Meaning |
  |---|---|
  | `no_alignment` | no alignment, or a failed one |
  | `uncovered_text` | text of unknown position that may be visible |
  | `too_few_lines` | (the window) fewer than `min_lines` pieces |

- `min_lines` defaults to 2. Where lines are nearly as wide as the window, many draws are then rejected as
  `too_few_lines`; single long lines need `min_lines=1`.
- Text that the aligner placed outside the crop is not visible and not in the label.
- **Wrong transcriptions that the aligner accepts are not detected.** For cleaner labels and fewer lines, lower
  `--max-cer` of `data align` ([measurements](experiments/2026_12_29_window_labels_on_real_lines.md)).

## Drawing

`PageWindows` is an endless map-style dataset: `windows[n]` depends only on the seed and `n`, not on the number of
workers. It picks lines by the index and reads only the records of one window.

- Only lines consecutive in `reading_order`, on one page and in one split, are combined. A missing line separates
  its neighbours. Windows follow the annotated order even where it is not the order of the text.
- Half of the windows start at a line start, the others at a random position.
- Augmentation runs on each line before the window is cut, and maps its spans. Raise `edge_margin` with strong slant:
  it shifts the tops of characters by up to about 0.7 `max_slant` line heights.

`Window.placement` maps every piece back to its line, crop columns and text range
([contracts](design/contracts.md#samples-slices-context-and-padding)). The gap is black and visible to the model;
the padding is masked.
