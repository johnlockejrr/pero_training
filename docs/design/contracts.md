# Data contracts

The types in `pero_training/contracts.py` are shared by data preparation, storage, models, training,
evaluation and export. This document defines their meaning; the code validates what can be validated
cheaply (shapes, dtypes, ranges, ordering) and raises `ContractError` otherwise.

## Coordinate frames

All horizontal positions are floats in pixels, `x` growing to the right. Four frames are used:

| Frame | Origin and unit | Produced by |
|---|---|---|
| **page** | pixels of the original page image | PAGE XML |
| **crop** | pixels of the stored, rectified line crop | the line cropper (#5) |
| **input** | pixels of the padded, resized model input of a batch | preprocessing (#18) |
| **token** | index `t` of a visual token | backbone / encoder |

- crop → page: through `CropGeometry.transform`, whose layout is defined by the cropper named in
  `CropGeometry.cropper` (name and version). Curved lines need the cropper's own mapping; a straight-line
  formula is not valid for them.
- crop → input: `LinePlacement`: `x_input = left_pad + scale * x_crop`, where `scale = input height / crop
  height`. Columns outside `[left_pad, left_pad + valid_width)` are padding.
- token → input: `VisualSequence`: token `t` is centred at `x_input = offset + t * stride`.

Positions in stored records (alignments) are always in the **crop** frame, so they stay valid when
preprocessing changes.

## Images

Stored line crops are `uint8` arrays `[height, width, 3]` in **BGR** order (OpenCV order; PERO OCR also feeds
BGR to its networks). The channel order and value range of *network input* are preprocessing settings
(`preprocessing.channel_order`), recorded with every model.

## Text and offsets

- `LineRecord.text` is the original transcription, unchanged: no normalization, stripping or case change.
- Text offsets are Python `str` indices: Unicode **code point** offsets into this raw text, half-open
  `[start, end)`.
- Normalization (NFC by default) and tokenization happen later and must keep a mapping back to raw offsets
  (#4). Substrings for cropped windows are selected on raw text and tokenized afterwards, never by slicing
  token IDs.
- Supported reading order: left to right within a line. Right-to-left and mixed-direction lines are stored
  losslessly but alignment and window cropping do not support them yet.

## Line records

`LineRecord` is one line crop with:

- `line_id` (required, stable across re-preparation), `document_id`, `page_id`, `reading_order` (index
  of the line in its page), `source` (dataset name used for sampling weights and per-source metrics);
- `geometry`: `CropGeometry` or `None` for imported pre-cropped lines;
- `alignment`: `Alignment` or `None` (never attempted).

Splits are assigned per document/page before lines are sampled, so that lines of one page never end up in
different splits.

## Alignments

An `Alignment` maps ranges of the raw text to horizontal extents in the crop frame:

- `source`: `ctc` (forced alignment: approximate positions, not glyph boxes), `page_glyph`, `page_word`
  (geometry from PAGE XML) or `synthetic` (exact, from rendering). Sources are never mixed silently.
- `status`: `aligned` (spans cover the whole text), `partial` (uncovered text ranges are unreliable) or
  `failed` (attempted and rejected; no spans).
- `spans`: `AlignedSpan(text_start, text_end, x_start, x_end, confidence)`, ordered by text, not
  overlapping in text and monotonic in `x`. A span may cover several code points (a base character with
  combining marks, a ligature, a word). Ranges whose boundary cannot be determined reliably are kept as one
  span or left uncovered; they are never split by guessing.
- `provenance`: model identifier and aligner version.

Window cropping (#10) uses only spans that lie completely inside a window (`Alignment.spans_within`).
Lines without a usable alignment remain valid for full-line training.

## Batches

- `LineBatch`: `images` `[B, 3, H, W]` float; per line a `LinePlacement`, `line_id` and raw `text`
  (empty at inference). `valid_mask()` gives `[B, W]`, True on line columns.
- `TargetBatch`: token `ids` `[B, L]` int64, `lengths` `[B]` int64 and `pad_id`. Positions at or beyond
  `lengths[i]` are padding and ignored by losses. Special token IDs (CTC blank, BOS, EOS, PAD) are defined
  by the tokenizer, never by the data.

## Visual sequences

Backbones and sequence encoders return a `VisualSequence`: `features` `[B, T, D]`, `lengths` `[B]` (valid
tokens per line), `stride` and `offset` (see coordinate frames). `padding_mask()` returns `[B, T]`, True on
padding, which is the convention of PyTorch attention masks. Objective heads (CTC, autoregressive decoder,
position heads) consume this type, so backbones and heads combine freely.

## Inference results

All model families return `InferenceResult(line_id, text, confidence, spans)`. `spans` are optional
`TokenSpan`s: ranges of the *predicted* text with an optional extent in the crop frame and confidence.
