# Windowed inference on B-MOD

**Date:** 2026-12-31 · **Issue:** [#10](https://github.com/michal-hradis/pero_training/issues/10), [#56](https://github.com/michal-hradis/pero_training/issues/56)
· **PR:** [#57](https://github.com/michal-hradis/pero_training/pull/57) (decoding), the windowed inference PR
(stacked on #57) · **Commit:** `7755d93` and the default batch size of 64 windows

## Question

The window-trained model reads windows of several lines. How accurately and how fast does it read whole pages
through [windowed inference](../windows.md#windowed-inference), compared with reading each line alone? And do
long lines survive being read in overlapping chunks?

## Setup

- **Model:** the window model of the [window training report](2026_12_30_window_training_on_bmod.md): the small
  encoder–decoder with auxiliary CTC, 20,000 steps, half of its batches windows of 3072 px with 32 px gaps.
- **Data:** all 52,091 lines of the 1,888 photos of the B-MOD validation set.
- **Hardware:** RTX 4090, bf16. Every run reads all lines, so the CERs are paired.

```bash
pero-training evaluate model windows.pt /data/bmod/valid --split valid --precision bf16 --output eval/native
pero-training evaluate model windows.pt /data/bmod/valid --split valid --precision bf16 --preset windowed \
    --workers 4 --output eval/windowed
#   --window-width 1024 --window-overlap 256   (narrow windows: most lines read in chunks)
#   --window-max-lines 1                       (one line per window)
python compare.py eval/native eval/windowed eval/w1024 eval/single
```

[compare.py](2026_12_31_windowed_inference_on_bmod/compare.py) resamples whole photos, 2,000 times, for 95%
intervals of the CER and of its difference from whole-line reading.

## Results

| Mode | CER | Difference from whole lines | Windows | Lines/s before #57 | Lines/s |
|---|---|---|---|---|---|
| whole lines (`native`) | 1.222% (1.063–1.392) | – | – | 92 | 279 |
| windowed, 3072 px | 1.228% (1.067–1.398) | +0.006 (−0.018 to +0.026) | 26,220 | 169 | **454** |
| windowed, 1024 px | 1.233% (1.076–1.405) | +0.012 (−0.016 to +0.037) | 86,487 | 140 | 370 |
| one line per window | 1.204% (1.047–1.371) | −0.018 (−0.039 to −0.001) | 52,103 | – | 229 |

"Lines/s" counts recognition time only, so loading and preparing pages are excluded. "Before #57" is the same code
without the cached decoder.

- **Accuracy:** every mode reads within ±0.04 points of whole lines. On printed B-MOD the context of neighbouring
  lines neither helps nor hurts.
- **Line splitting:** with 3072 px windows, 15 of the 26,220 windows predicted the wrong number of lines. Their 35
  lines were read again alone (`--on-mismatch reread`). No output reached the token limit; whole-line reading
  cut 3 lines.
- **Long lines:** with 1024 px windows, 33,028 lines (63%) are wider than a window and were read in 68,677
  overlapping chunks. The CER rose by only 0.012 points (interval includes 0), so the chunks are joined correctly.
  With 3072 px windows only 12 lines are that long.
- **Speed:** windowed reading is 1.6× faster than whole lines. Its batches hold fixed-width windows of several
  lines, which leaves less padding and needs fewer decoding steps per line.
- **GPU use:** decoding was limited by how fast the host launches kernels. Before #57, utilization was 15–40%;
  with the cached decoder and CUDA graphs it averages 71% (28–95%) during windowed reading.

## Conclusion

Windowed inference reads pages as accurately as line-by-line reading and, with the cached decoder, 1.6× faster.
That makes it the better way to run a window-trained model. Long lines can be read in chunks without a measurable
loss. Whether context helps on handwriting, where neighbouring lines share the writer, remains open.

## Limitations

- One model, one printed dataset and one seed.
- Lines come from B-MOD's page index, in reading order. Grouping lines into pages and ordering them elsewhere is
  left to the caller.
- The speeds were measured on one GPU that ran nothing else. The pipeline still keeps one CPU core busy.
