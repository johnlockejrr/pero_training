# Data preparation

Line datasets are prepared once from page images annotated with PAGE XML, or imported from already
cropped line images. Crop generation is separate from training-time augmentation (#18).

```bash
# Crop every transcribed line of PAGE XML pages (directories are searched recursively).
pero-training prepare page-xml data/page_xml --images data/images --output datasets/brno \
    --source brno_hwr --split train=0.8,val=0.1,test=0.1 --workers 8

# Import cropped line images from a line list: one "<image path> <transcription>" per line.
pero-training prepare lines lines.all --images data/lines --output datasets/brno_lines \
    --document-pattern '^(.*)-r\d+-l\d+$' --split train=0.8,val=0.1,test=0.1
```

Both commands print totals of written and skipped lines and write a [directory dataset](#output).
Sharded LMDB output (#2) will use the same preparation code.

## Pages and images

- Inputs are PAGE XML files, directories (searched recursively for `*.xml`) or glob patterns. Any PAGE
  schema version is read; namespaces are ignored.
- The page ID is the XML file stem and must be unique across all inputs. Line IDs are
  `<page ID>/<TextLine id>`, so they are stable across re-preparation.
- The page image is looked up in `--images` (default: the XML file's directory): the `imageFilename` as
  given, its base name, then any file with a known image extension whose stem is the `imageFilename` stem
  or the XML stem (e.g. `Brno_HWR-00001.xml` ↔ `Brno_HWR-00001.jpg` when `imageFilename="00001"`).
- Lines follow the page reading order: regions listed in `ReadingOrder` first, in its order, then the
  remaining regions in document order; lines in document order within a region. `reading_order` is the
  line's index in that order.

## Line geometry and crops

Each line needs a baseline and its heights above and below the baseline (PERO's
`custom="heights_v2:[up,down]"`). Without heights they are estimated from the line polygon (median
distance from the baseline to the polygon along the baseline normals) and the record notes it
(`heights_estimated` in the crop transform, counted under `notes`).

The cropper rectifies curved lines: crop column `u` follows the baseline by arc length, crop row `v` lies
on the local baseline normal (`pero_training/prepare/transform.py`, ported from line_refinement). Points
map between page and crop in both directions; every record stores the transform parameters
(`geometry.transform`, cropper `curved-arc@1`), so crop positions (alignments, predictions) can be
mapped back to the page.

The vertical extent is set by the `crop` config section:

| Key | Default | Meaning |
|---|---|---|
| `height` | 48 | crop height in pixels |
| `mode` | `line_height` | `line_height`: the crop spans `vertical_scale` × the heights above and below the baseline; the baseline row follows their ratio. This is the geometry of PERO OCR's cropper (its models use 48 px and 1.15). `ascender`: the baseline is at `baseline_position` × height and the scale is set by the height above the baseline × (1 + `top_padding`); robust to unreliable descender heights. |
| `vertical_scale` | 1.15 | `line_height` mode |
| `baseline_position`, `top_padding` | 0.7, 0.4 | `ascender` mode |
| `horizontal_padding` | 0.0 | extends both baseline ends by this fraction of the line height (context beyond the baseline) |
| `smoothing_sigma` | 0.0 | baseline smoothing in page pixels; 0 interpolates the annotation exactly |
| `min_width` | 4 | narrower crops are rejected |

The crop scale is the same horizontally and vertically, so crop width follows the line length. Areas
outside the page replicate the nearest page pixel. The geometry matches PERO's cropper; pixel-exact parity
with PERO's own implementation is not claimed here (see #9).

## Transcriptions and words

The transcription is the line's first `TextEquiv/Unicode`, stored unchanged. Lines without a
`TextEquiv` (`no_text`) or with a whitespace-only transcription (`empty_text`, unless `--keep-empty`)
are skipped.

If the line's `Word` elements spell out its transcription in order, their polygons become a
`page_word` alignment (text ranges with crop x extents); otherwise the words are ignored and counted
under `notes.words_not_aligned`.

## Splits and documents

`--split train=0.8,val=0.1,test=0.1` assigns whole **documents** to splits by a hash of the document ID,
so the assignment is reproducible and lines of one document never end up in different splits. The
document ID is the page ID, or group 1 of `--document-pattern` applied to the page ID (line ID for line
lists). A pattern that does not match an ID is an error.

## Problems, parallelism and restart

Nothing is silently replaced: unusable lines and pages are skipped and counted by reason
(`bad_page_xml`, `missing_image`, `unreadable_image`, `image_size_mismatch`, `bad_line_id`, `no_text`,
`empty_text`, `no_baseline`, `no_heights`, `bad_geometry`, `too_narrow`, `invalid_record`). Messages
are logged and the first 1000 are kept in `dataset.json`.

`--workers N` processes pages in N processes. Results are written in input order, so the output does not
depend on N. Line lists are streamed in chunks of 1000 lines.

An interrupted preparation continues with `--resume`: completed pages (or list chunks) are skipped and
records of an interrupted one are dropped and redone. A resumed run must use the same settings (inputs,
grouping, crop config, image format); otherwise it is refused.

## Output

A directory dataset (`pero_training/data/directory.py`):

```
dataset.json      format version, settings, totals (written when the preparation completes)
settings.json     settings of the run (checked on resume)
manifest.jsonl    one record per line: image path, text, IDs, reading order, split, geometry, alignment
completed.jsonl   completed units with their statistics
images/<page ID>/<line id>.jpg
```

`read_directory_dataset(path)` returns the records as `LineRecord`s. Images are JPEG (quality 95) by
default or PNG (`--image-format png`); PNG/JPEG line images imported from lists in the same format are
copied byte for byte.
