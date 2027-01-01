# Data preparation

Line datasets are prepared once, from page images with PAGE XML or from line images that are already cropped.

```bash
# Crop every transcribed line of PAGE XML pages (files, globs, or directories searched recursively).
pero-training prepare page-xml data/page_xml --images data/images --output datasets/brno \
    --source brno_hwr --split train=0.8,val=0.1,test=0.1 --workers 8

# Import line images from a list: one "<image path> <transcription>" per line.
pero-training prepare lines lines.all --images data/lines --output datasets/brno_lines \
    --document-pattern '^(.*)-r\d+-l\d+$' --split train=0.8,val=0.1,test=0.1

# Import a legacy PERO dataset: an image LMDB keyed by the image names of the line list.
pero-training prepare lines lines.trn --images-lmdb lines.lmdb --output datasets/legacy
```

Then screen the dataset: [`data align` and `data screen-export`](alignment.md#screening) drop or trim the lines
whose transcription does not match the image, and write the dataset to train on.

The output is an [LMDB dataset](datasets.md), or with `--format directory` a
[directory dataset](#directory-datasets) for inspection. `pero-training data convert` turns the latter into LMDB.

## Pages

- Any PAGE schema version is read. The page ID is the XML file stem and must be unique across all inputs; line
  IDs are `<page ID>/<TextLine id>`.
- **ALTO** files (any version, recognized by their root element) are read as well, with `fileName` as the
  image name:
  - **Baseline:** `BASELINE` is a point list, or a single y value across the line box.
  - **Polygon:** `Shape/Polygon`, else the line box.
  - **Text:** the `String` and `HYP` contents, separated by spaces where an `SP` stands or between `String`s. A
    soft hyphen (U+00AD) in `HYP` becomes `-`.
  - **Heights** are estimated (ALTO has none); word boxes are not read.
  - **Units:** only pixel coordinates (`MeasurementUnit` `pixel` or missing).
  - **Pages:** one `Page` per file; a file with more is refused. Without `WIDTH`/`HEIGHT`, the page size is not
    compared with the image.
- **Image lookup** in `--images` (default: next to the XML): `imageFilename` as given, its base name, then any
  image whose stem equals the `imageFilename` stem or the XML stem.
- **Order:** lines follow the `ReadingOrder` hierarchy, depth-first. Ordered groups are sorted by `index`,
  unordered ones keep document order, and unlisted regions come last. Within a region, document order holds.
- **`page_number`** counts the pages of a document from 0 in the natural order of their IDs (`p2` before
  `p10`). It is computed over all inputs. Imported line lists have no page number or region.
- **Transcription:** the first `TextEquiv/Unicode` of the line, stored unchanged. Lines without one, or with
  only whitespace, are skipped (`--keep-empty` keeps the latter).

## Splits

`--split` assigns whole **documents** by a hash of the document ID, so the assignment is reproducible and a
document never spans two splits. The document ID is the page ID (line ID for line lists), or group 1 of
`--document-pattern` applied to it. A pattern that does not match an ID is an error.

If a dataset holds several images of the same text, give them one document ID; otherwise the same text can land
in training and test.

## Line crops

A line needs a baseline and its heights above and below it (PERO's `custom="heights_v2:[up,down]"`, or
`{"heights": [up, down]}` of newer versions). Missing
heights are estimated from the line polygon and counted under `notes`.

The cropper (`curved-arc@1`, `pero_training/prepare/transform.py`) rectifies curved lines: crop columns follow
the baseline by arc length, rows lie on its normals. The scale is the same in both directions. Areas outside the
page repeat the nearest pixel. Each record stores the transform, so positions map between page and crop.

| `crop` key | Default | Meaning |
|---|---|---|
| `height` | 48 | crop height in pixels |
| `mode` | `line_height` | `line_height`: the crop spans `vertical_scale` × the heights around the baseline, as in PERO OCR. `ascender`: fixed baseline row, scaled by the height above the baseline; robust to unreliable descender heights |
| `vertical_scale` | 1.15 | `line_height` mode |
| `baseline_position`, `top_padding` | 0.7, 0.4 | `ascender` mode: baseline row, and extra height above, as fractions |
| `horizontal_padding` | 0.0 | extends both baseline ends by this fraction of the line height |
| `smoothing_sigma` | 0.0 | baseline smoothing in page pixels |
| `margin_vertical`, `margin_horizontal` | 0.0 | extra rows and columns stored on each side, as fractions of `height` |
| `min_width` | 4 | narrower crops are rejected |
| `cropper` | `curved-arc@1` | algorithm and version, recorded with datasets and models |

For the differences from PERO's own cropper, see [export](export.md#page-cropping-in-pero-ocr).

**Margins** give geometric [augmentation](augmentation.md#geometry) real image content beyond the line. The
centre of the stored image, the *plain* crop, shows the same page positions as a crop without margins, up to
[JPEG noise](experiments/2026_12_24_crop_margins.md), and all crop coordinates refer to it. Start with `margin_vertical=0.25` and
`margin_horizontal=0.125`, about 55% more pixels. Keep the horizontal margin small: another line may follow.

## Word and glyph geometry

PAGE `Word` and `Glyph` elements become an [alignment](design/contracts.md#alignments) of the record. Polygons
are mapped through the crop transform and clipped to the crop. Text is matched sequentially in document order,
never by searching, which could pick the wrong occurrence of a repeated word.

- **Words** (`page_word`) are used only if each has a polygon and a text, together they spell the transcription
  exactly (whitespace aside), and their x extents are monotonic. Otherwise they are ignored and counted under
  `notes.words_not_aligned`.
- **Glyphs** (`page_glyph`) are anchored by words that spell the transcription; a word without a text is spelled
  by its glyphs. The glyphs of a word must spell it exactly, with polygons and monotonic x extents; otherwise
  the word's text stays uncovered.
  - Texts are compared decomposed (NFD), while offsets refer to the raw text. A glyph of several code points is
    one span, and glyphs that split one raw character are merged.
- **Choice:** complete `page_glyph`, else `page_word`, else partial `page_glyph`. Sources are never mixed. Lines
  with glyphs but no complete glyph alignment are counted under `notes.glyphs_incomplete`.

The whitespace between words is not covered, so lines of several words are `partial`. Lines without geometry can
get CTC alignments from [`data align`](alignment.md). Glyph alignment has been
[tested on real line geometry](experiments/2026_12_29_page_glyph_alignment_on_bmod.md), but not on human glyph
annotations.

## Problems and restart

- **Skipped input is counted by reason** (`bad_page_xml`, `missing_image`, `unreadable_image`,
  `image_size_mismatch`, `bad_line_id`, `no_text`, `empty_text`, `no_baseline`, `no_heights`, `bad_geometry`,
  `too_narrow`, `too_wide` (a crop beyond OpenCV's 32,767 columns: broken geometry), `invalid_record`). The first 1000 messages are kept in `dataset.json`.
- **Line IDs must be unique.** LMDB datasets detect duplicates between units only at the end, and then stay
  unfinished; directory datasets stop at the first one.
- **`--workers N`** does not change the output or its order, and memory stays bounded.
- **`--resume`** skips committed pages (or chunks of 1000 list lines). The settings and inputs must be the same.
  Settings are checked, but the contents of the input files are not. Only one writer per dataset is allowed.

## Directory datasets

```
dataset.json      format version, settings, totals (written on completion)
settings.json     settings of the run (checked on resume)
manifest.jsonl    one record per line: image path, text, IDs, reading order, split, geometry, alignment
completed.jsonl   commit log: finished units with their statistics
pending.json      the unit being written (only during writing or after a crash)
images/<xx>/<line ID, URL-encoded>.jpg     (xx: first two hex digits of the SHA-1 of the line ID)
```

`read_directory_dataset(path)` returns `LineRecord`s. Images are JPEG (`--jpeg-quality`, default 95) or PNG
(`--image-format png`); imported images already in that format are copied byte for byte. On resume, everything
after the last committed unit is removed; damage to committed data is reported, not repaired.
