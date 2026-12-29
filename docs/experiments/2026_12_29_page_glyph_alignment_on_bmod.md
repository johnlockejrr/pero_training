# PAGE glyph alignment on B-MOD

**Date:** 2026-12-29 · **Issue:** [#19](https://github.com/michal-hradis/pero_training/issues/19) · **PR:** [#35](https://github.com/michal-hradis/pero_training/pull/35) (commit `e33113b`) ·
Backfilled on 2026-12-29 from the PR.

## Question

Does page preparation hold up on a large real dataset, and does glyph alignment work on real line geometry?

## Setup

OCR_B-MOD (Brno Mobile OCR, printed text photographed with phones, `page_xml_fixed`), default crop, 10
workers. B-MOD has no `Word` or `Glyph` elements, so a second run used CTC-derived ones:

1. Every 20th page was taken: 986 pages, 25,532 lines.
2. `data align` with the PERO universal CTC model (2025-03-19) aligned 17,664 lines, 1,348 partially, and
   rejected 6,520 as `recognition_mismatch` (mean line CER 0.19).
3. The spans were mapped to the page with `crop_to_page` and written as `Glyph` and `Word` elements. One aligned
   line in 20 got words only, and another one in 20 a corrupted glyph text.
4. The pages were prepared again.

The injection script was not kept.

## Results

**Full preparation:** 19,725 pages and 515,400 lines in 35 minutes. Nothing was skipped; no alignments, as
expected.

| Injected | Lines | Result |
|---|---|---|
| complete glyphs | 15,898 | 15,897 `page_glyph`, 1 `page_word` |
| words only | 883 | `page_word` |
| one corrupted glyph | 883 | `page_word` |
| some glyphs missing | 1,348 | `page_word` |
| nothing | 6,520 | none |

- Glyph text ranges equal the CTC spans on all 15,897 lines. Their 1.6M edges come back within 0.008 px on
  average and 1.0 px at most.
- The one fallback ends in a 1 px comma at the crop edge, which the round trip clips to zero width.

## Conclusion

Preparation scales, and the mapping, text matching and fallbacks work on real geometry. Two gaps remain:

- **Human glyph annotations are untested**, because no available dataset has them. In particular, overlapping
  glyphs that start left of their predecessor make a word unusable; how often that happens is unknown.
- **No model has been trained on B-MOD** yet.
