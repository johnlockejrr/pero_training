# Windowed inference on B-MOD

**Date:** 2026-12-31 · **Issue:** [#10](https://github.com/michal-hradis/pero_training/issues/10), [#56](https://github.com/michal-hradis/pero_training/issues/56)
· **PR:** [#57](https://github.com/michal-hradis/pero_training/pull/57) (decoding), [#58](https://github.com/michal-hradis/pero_training/pull/58)
· **Code:** `main` after #58, with `--max-lines` for the whole-line runs

## Question

The window-trained model reads windows of several lines. How accurately and how fast does it read whole pages
through [windowed inference](../windows.md#windowed-inference), compared with reading each line alone? And do
long lines survive being read in overlapping chunks?

## Setup

- **Model:** the window model of the [window training report](2026_12_30_window_training_on_bmod.md): the small
  encoder–decoder with auxiliary CTC, 20,000 steps, half of its batches windows of 3072 px with 32 px gaps.
- **Data:** all 52,091 lines of the 1,888 photos of the B-MOD validation set. A line is 1,110 px wide on average at
  the model's height of 48 px (median 1,086, at most 3,615), so a 3072 px window holds about two lines.
- **Hardware:** RTX 4090, bf16, nothing else running. Every run reads all lines, so the CERs are paired.

```bash
pero-training evaluate model windows.pt /data/bmod/valid --split valid --precision bf16 --output eval/native
pero-training evaluate model windows.pt /data/bmod/valid --split valid --precision bf16 \
    --max-pixels 9437184 --max-lines 256 --output eval/native-big   # the pixels of 64 windows per batch
pero-training evaluate model windows.pt /data/bmod/valid --split valid --precision bf16 --preset windowed \
    --workers 4 --output eval/windowed                                # 64 windows per batch
#   --window-width 1024 --window-overlap 256   (narrow windows: most lines read in chunks)
python compare.py eval/native eval/native-big eval/windowed eval/w1024
```

[compare.py](2026_12_31_windowed_inference_on_bmod/compare.py) resamples whole photos, 2,000 times, for 95%
intervals of the CER and of its difference from whole-line reading.

## Results

| Mode | Batch | CER | Difference from whole lines | Lines/s | Total time |
|---|---|---|---|---|---|
| whole lines (`native`, defaults) | ≤ 32 lines, ≤ 2.0 Mpx | 1.222% (1.063–1.392) | – | 359 | 147 s |
| whole lines, larger batches | ≤ 256 lines, ≤ 9.4 Mpx | 1.223% | +0.001 | **605** | **88 s** |
| windowed, 3072 px | 64 windows, 9.4 Mpx | 1.230% (1.069–1.399) | +0.008 (−0.013 to +0.027) | 456 | 151 s |
| windowed, 1024 px | 64 windows, 3.1 Mpx | 1.208% (1.050–1.377) | −0.014 (−0.040 to +0.008) | 371 | 213 s |

"Lines/s" counts recognition only. "Total time" also includes reading the data and, for the windowed runs,
preparing the pages.

- **Accuracy:** every mode reads within ±0.04 points of whole lines. On printed B-MOD the context of neighbouring
  lines neither helps nor hurts.
- **Line splitting:** with 3072 px windows, 15 of the 26,220 windows predicted the wrong number of lines. Their 35
  lines were read again alone (`--on-mismatch reread`). No output reached the token limit; whole-line reading
  cut 3 lines.
- **Long lines:** with 1024 px windows, 33,028 lines (63%) are wider than a window and were read in 68,677
  overlapping chunks. On these lines CER was 1.158% against 1.175% read whole. Predictions more than 5 characters
  shorter than the whole-line prediction were as rare as longer ones (17 and 21 lines), so the chunks are not
  losing text. B-MOD has few repetitive lines, though; the merge's handling of dot leaders and number columns is
  covered by unit tests only. With 3072 px windows only 12 lines are that long.
- **Speed:** at the same batch size in pixels, reading whole lines is faster: 605 against 456 lines/s, and 88 s
  against 151 s in total. An earlier version of this report found windowed reading 1.6 times faster, but it
  compared against whole-line batches capped at 32 lines. Windows hold about 115 characters, and the decoder
  writes them one token at a time, so a batch of windows needs more decoding steps than a batch of lines. Preparing
  the pages also adds time that whole-line loading does not have.

### Decoding with a key/value cache and CUDA graphs

[benchmark.py](2026_12_31_windowed_inference_on_bmod/benchmark.py) decodes one batch of 64 windows (up to 150
tokens) three ways: rerunning the decoder over the whole prefix at every step (`greedy_generate`), the key/value
cache of [#57](https://github.com/michal-hradis/pero_training/pull/57), and the cache with each step replayed as
a CUDA graph.

| Precision | Full prefix | Cache | Cache + CUDA graphs | Same tokens as full |
|---|---|---|---|---|
| bf16 | 563 ms | 546 ms | **86 ms** | 63 / 64 |
| fp32 | 632 ms | 474 ms | **146 ms** | 64 / 64 |

The cache alone hardly helps. The decoder is small, so its steps are limited by how fast the host launches
kernels, and graphs remove that limit. The single bf16 difference is a near-tie broken differently by rounding.
GPU utilization during windowed reading rose from 15–40% before #57 to 71% on average (28–95%) with it. On the
whole validation set, whole-line reading with default batches went from 92 to 359 lines/s.

## Conclusion

Windowed inference reads pages as accurately as line-by-line reading, and long lines can be read in overlapping
chunks without a measurable loss. It is not faster: at equal batch sizes, whole lines are read 1.3 times faster.
So on printed text, windowed reading pays off only where the model needs windows, such as lines that do not fit
one input. Whether the context helps on handwriting, where neighbouring lines share the writer, remains open.

## Limitations

- One model, one printed dataset and one seed.
- Lines come from B-MOD's page index, in reading order. Grouping lines into pages and ordering them elsewhere is
  left to the caller.
- The speeds were measured on one GPU that ran nothing else. Both pipelines still keep one CPU core busy.
