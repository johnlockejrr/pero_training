# Multi-line windows

`pero_training.data.windows` builds samples that show several consecutive lines of a page. The lines, resized to
the model's line height, are laid side by side in reading order; a **window** is a piece of this sequence at most
`width` columns wide, and may start and end inside a line. Its label is the text of the shown pieces, joined by `\n`.

The [trainer](#training) mixes window batches with line batches, [`evaluate windows`](#evaluation) measures how a
model reads windows, and [windowed inference](#windowed-inference) reads the lines of whole pages through windows.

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

## Training

```yaml
data:
  datasets:
    - {name: bmod, path: /data/bmod/train, alignments: /data/bmod/train-alignments}
    - {name: valid, path: /data/bmod/valid, alignments: /data/bmod/valid-alignments, weight: 0,
       train_splits: [], validation_splits: [valid]}
  max_pixels: 6000000
  windows: {fraction: 0.5, validation_windows: 500}   # width, gap, min_lines, ... as in configs/base.yaml
```

- **Batches.** A share `fraction` of the training batches are window batches; whether batch `n` of a rank is one is
  drawn from the seed, the rank and `n`, so `--resume` continues the same stream. A window batch has
  `max_samples` windows, by default as many as `data.max_pixels` allows (at most `data.max_samples`).
- **Resume.** The alignment set may move with its dataset (`alignments` may change like `path`). Its content is part
  of the data fingerprint, so aligning again, also in place, makes `--resume` refuse the run.
- **Lines.** Windows use the training lines that have alignment spans, from the dataset's alignment set
  (`alignments`) or stored with the records (PAGE word and glyph geometry). Unaligned lines separate their
  neighbours, so no window is rejected for them. Starts are drawn uniformly over the columns of all such lines;
  the dataset weights apply only to line batches.
- **Augmentation** of the run applies to the lines of a window before it is cut (geometry, JPEG) and to the whole
  window on the device (pixel operations).
- **Vocabulary.** A new model gets the line separator `\n` appended to `training.vocabulary` if it lacks it.
  `--init` from a checkpoint without it is refused unless `training.finetune.extend_vocabulary` adds it
  ([fine-tuning](training.md#fine-tuning)); or start a new model, or copy a CTC encoder with `--init-encoder`.
- **Validation.** Every validation also reads `validation_windows` windows, drawn with a fixed seed from all
  validation lines with alignments (also beyond `data.validation_lines`). The log gets a `validation_windows`
  group, and `validation/step_XXXXXXXX/` gets `windows.jsonl`; `metrics.json` has them under `windows`. The best
  checkpoint is still chosen by the CER of the lines.
- **Logged throughput** counts a window as one sample (`lines_per_s`).
- **Evidence:** with `fraction: 0.5` on B-MOD the small encoder–decoder reads windows at 0.96% CER with 99.95%
  correct line counts, for 0.03 points of single-line CER
  ([report](experiments/2026_12_30_window_training_on_bmod.md)).

## Evaluation

```bash
pero-training evaluate windows model.pt /data/bmod/valid --alignments /data/bmod/valid-alignments \
    --windows 1000 --output eval/windows
```

It draws windows like validation (`--seed`, default 0; geometry from the model's `data.windows` unless set with
`--width`, `--gap`, `--min-lines`) and writes `metrics.json` and `windows.jsonl`. A model trained on lines only can
be evaluated too: it never writes a line break, which shows in the break metrics.

The prediction is split at line breaks like the label, and each line is compared as
[evaluation text](evaluation.md#definitions). Metrics are micro-averaged over the windows:

| Metric | Meaning |
|---|---|
| `cer` | character error rate of the window text; a missing or extra line break is one error |
| `cer_without_breaks` | the same with line breaks replaced by spaces: reading errors only |
| `wer` | word error rate of the window text |
| `line_count_accuracy` | share of windows with as many predicted lines as shown lines |
| `missing_breaks`, `extra_breaks` | the differences in the number of lines, summed over the windows |
| `line_cer` | line-by-line CER of the windows with the right number of lines (`line_cer_windows`) |
| `exact_windows` | windows read without any error |

`metrics.json` also records the alignment set and its fingerprint and `min_confidence`, which decide what is drawn,
and `unterminated_windows`: windows whose output reached the decoder's token limit `model.decoder.max_length`
(`max_output_tokens`) and was cut. A full window of printed text has a few hundred characters, so keep this limit
well above the longest window text; cut windows count as errors.

## Windowed inference

`pero_training.inference.windowed` reads the lines of a page with a window-trained model. No alignment is needed:
only whole lines are packed, and long lines are cut into overlapping chunks.

```bash
pero-training evaluate model model.pt /data/bmod/valid --preset windowed --precision bf16 --output eval/windowed
```

```python
reader = WindowedReader(
    build_recognizer(loaded.model, loaded.tokenizer), WindowedSettings(width=3072, gap=32)
)
predictions = reader.read_page(records)  # the LineRecords of one page in reading order -> one Prediction each
```

- **Packing.** The lines of a page, in reading order and resized to the line height, are added to a window while
  they fit into `width` columns (`--window-max-lines` caps their number). Lines are separated by `gap` black columns,
  as in training. The prediction is split at `\n`, and the parts go to the window's lines in order.
- **Mismatch.** If a prediction has a different number of lines from the window, the parts cannot be assigned. With
  `--on-mismatch reread` (default) each line of that window is read again alone. With `keep`, the parts are assigned
  in order: missing lines are empty, and surplus parts join the last line.
- **Long lines.** A line wider than `width` is read in chunks of `width` columns that overlap by at least
  `--window-overlap` columns (default 384, 8 line heights); the last chunk ends at the line's end. A chunk edge may
  cut through a character, which the neighbouring chunk then shows whole. Neighbouring chunk texts are joined where they
  agree. The overlap length is chosen by how well the end of one text matches the start of the next, and among
  equally good lengths the one closest to the expected overlap wins. So repetitive text (dot leaders, columns of
  numbers) is neither duplicated nor cut. With `--window-overlap 0` the texts are concatenated.
- **Defaults.** `width` and `gap` come from the model's `data.windows`, and the line height from its preprocessing.
  Lines are grouped into pages by the index (`page`, `reading_order`); lines without a page are read alone.
- **Confidence.** Each line gets its window's confidence, or the lowest confidence of its chunks.

On B-MOD, windowed reading matched whole lines (1.23% against 1.22% CER), and 63% of the lines read in 1024 px
chunks lost nothing measurable. It was not faster: at equal batch sizes, whole lines were read 1.3 times faster
([report](experiments/2026_12_31_windowed_inference_on_bmod.md)).

`metrics.json` records the settings and counts under `inference.windows`: windows, chunked lines, mismatched windows
and re-read lines. A model trained without windows is refused: it never writes `\n`.
