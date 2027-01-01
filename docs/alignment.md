# Offline alignment

`pero-training data align` finds which part of each line crop shows each piece of its transcription, by forced
alignment with a CTC model. [Multi-line windows](windows.md) and position targets
([#12](https://github.com/michal-hradis/pero_training/issues/12)) need this; whole-line training does not. The
same run also [screens](#screening) every transcription, and `data screen-export` writes a copy of the dataset
without the training lines that do not match their image. Screen every training set before training.

```bash
pero-training data align DATASET --model MODEL --output ALIGNMENTS [--split train ...] [--resume]
pero-training data align-preview DATASET --alignments ALIGNMENTS --output preview.png [--status failed]
pero-training data stats DATASET --alignments ALIGNMENTS
pero-training data screen-export DATASET --alignments ALIGNMENTS --output SCREENED [--split train ...]
```

`MODEL` is a CTC checkpoint or bundle of this package, or a PERO CTC engine (`ocr_engine.json`, which needs torch
< 2.16). Use one that reads the dataset's script and style well; lines it cannot read fail the checks below.

## Method

1. **Units.** The text is normalized as the model expects (NFC for engines not exported here) and cut into
   characters with their combining marks. Each unit keeps its raw-text range.
2. **Forced alignment** (`pero_training.alignment.viterbi`) finds the most probable CTC path that spells exactly
   these units. A symbol the model lacks becomes a wildcard that scores as the best text class of each frame. The
   paths equal those of `pero_ocr.core.force_alignment` (tested).
3. **Spans.** The boundary between two units is the middle between their emissions. The first and last spans
   extend `--edge-margin` line heights (default 0.25) beyond their emissions, clipped to the crop. A unit emitted
   only in the padding is not visible in the crop: it gets no span and the line becomes `partial`.
4. **Confidence** is the mean probability of a unit's labels over its emission frames.

The resulting [`Alignment`](design/contracts.md#alignments) has source `ctc`; its provenance names the aligner
version and digests of the model.

## Quality checks

A line fails (`failed`, no spans) for one of these reasons:

| Reason | Condition |
|---|---|
| `empty_text` | the transcription is empty |
| `too_few_frames` | the text needs more frames than the line has |
| `unsupported_symbols` | more than `--max-unsupported` (0.1) of the units contain symbols the model lacks |
| `recognition_mismatch` | the model's own transcription differs by a CER above `--max-cer` (0.3) and by more than one error |
| `low_confidence` | every span was dropped by `--min-confidence` |
| `outside_crop` | every unit was emitted outside the crop or dropped |
| `too_wide` | the line alone exceeds `--max-pixels` |

`recognition_mismatch` catches transcriptions that do not belong to the image. Spans below `--min-confidence`
(default 0) are dropped and the line becomes `partial`. The defaults are provisional
([#34](https://github.com/michal-hradis/pero_training/issues/34)). Failed and partial lines stay usable for
whole-line training.

Each line's report stores the reason, the model's transcription and its CER, the path score, and the numbers of
unsupported, dropped and outside units.

## Alignment sets

Alignments go into a separate directory, so the dataset stays unchanged and its images are not copied:

```
alignments.json       format, identity of the dataset, settings, summary (written on completion)
settings.json         settings of the run (checked on resume)
alignments.lmdb       one entry per aligned line: line ID, alignment, report
index/                the dataset's flags and alignment-source columns with the set applied
```

```python
dataset = LineDataset("data/train", alignments="data/train-alignments")
dataset[i].alignment  # the set's alignment of line i
dataset.index.has_flags(IndexFlags.ALIGNED_SPANS)  # mask of the lines with usable spans
```

- Lines in the set carry its alignment instead of their own; other lines keep theirs.
- A set belongs to one dataset in one order. Opening it with other records or another order is refused.
- `--resume` continues after the last committed chunk (`--chunk-lines`, default 10,000). The dataset, model,
  limits, selection and batching must be the same.

## Screening

Screening finds lines whose transcription does not match the image: a wrong transcription, text missing at the
end of the line or added to it, or words inserted or left out. It uses the forced path of the alignment
(`pero_training.alignment.screen`):

1. **Regret.** At each frame, how much less probable the forced path (the transcription) is than the model's
   best class, in nats. Where the transcription matches the image it is near zero.
2. **Characters.** Each character of the transcription is *bad* when even its best frame has a regret above
   `--screen-threshold` (5). Each stretch the model reads as a character where every frame has a high regret and
   no character of the transcription is emitted is an *extra* character, always bad: text the image shows but the
   transcription lacks. Characters the model lacks (wildcards) cannot be judged and count neither way; a line
   with too many of them (it fails the alignment as `unsupported_symbols`) gets no verdict.
3. **Runs.** Any `--screen-window` (5) consecutive characters with at least `--screen-min-bad` (3) bad ones make a
   bad run; a line shorter than the window needs proportionally fewer (one bad character drops a line of one
   character, two a line of two or three). A single wrong character, a model error or a transcription
   convention the model does not follow (such as the long s read as `s`), is tolerated; a wrong, inserted or
   missing word of three or more letters is not.
4. **Verdict** of each line, stored in its report (`screen`) and counted in `alignments.json`:

   | Verdict | When | Export |
   |---|---|---|
   | `keep` | no bad run | copied unchanged |
   | `trim` | bad runs only at the ends of the line | cut to the kept text and crop columns |
   | `drop` | a bad run inside the line (`inner_error`) or over all of it (`whole_line`), less than `--screen-min-kept` (0.5) of the characters left after trimming (`too_much_trimmed`), no word boundary to cut at (`no_word_boundary`), or no forced path (`no_path`) | left out |

A trimmed line is cut at a word boundary: its text starts after the space that follows the wrong part and ends
before the space that precedes it. When the image shows text beyond the transcription, only the crop is cut.
The crop is cut halfway between the last kept emission and the first ink the model reads beyond it, but at
least the aligner's `edge_margin` (0.25 line height) from the emission unless the model reads ink closer; text
of the transcription that the image lacks is not ink. The trimmed crop loses its column margins, its record its
own alignment, and its crop transform is cut to the kept columns (`trimmed_from` keeps them), so the geometry
still describes the image.

**Only the `train` split is screened** unless `--split` names others: the lines of other splits are copied
unchanged. Screening a test set removes mostly lines the screening model misreads, which flatters that model
and every model like it. Lines without a verdict (not aligned, too wide, too many unsupported symbols) are
copied unchanged and counted as `unscreened`. The exported dataset keeps the source's settings
(`source_settings`), so training still checks its crop geometry. An alignment set made without screening is
refused.

With synthetic errors, the defaults keep 95–99% of the lines of four or more words of five printed datasets
(84–100% of shorter lines) and handle 90% of the corruptions, that is, drop them or trim them correctly. A wrong
end is mostly trimmed correctly, and a whole wrong transcription is always found. Changes of one or two letters
are rarely found ([calibration](experiments/2027_01_01_ctc_screening_with_synthetic_errors.md)). Screening judges
transcriptions by a model: a model that reads a script or style poorly drops correct lines. Check the drop rate
of each dataset: a high one means the model, not the data, is the problem.

## Selecting text for a window

`Alignment.text_within(x_start, x_end, text)` returns the raw-text range shown completely by a crop interval, or
None if uncovered text may also be visible there: between the selected spans, or next to them where the interval
reaches past them. Pass the raw `text` to accept uncovered whitespace, which PAGE alignments always have.
[Multi-line windows](windows.md) are built with it.

## Accuracy and limits

- Spans are approximate, not glyph boxes: CTC emissions are peaks. Leave about 0.1 line height as a margin when
  cutting windows ([measurements](experiments/2026_12_25_ctc_alignment_accuracy.md)).
- Wildcard positions are less reliable than others.
- Only left-to-right lines are supported.
- Judge positions against independent labels, not against other CTC alignments.
