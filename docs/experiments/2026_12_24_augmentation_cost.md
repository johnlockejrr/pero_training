# Cost of training-time augmentation

**Date:** 2026-12-24 · **Issue:** [#18](https://github.com/michal-hradis/pero_training/issues/18) · **PR:** [#26](https://github.com/michal-hradis/pero_training/pull/26) ·
Backfilled on 2026-12-29 from the PR and the former `docs/augmentation.md`.

## Question

Can CPU workers do the geometric augmentation, and which operations belong on the GPU?

## Setup

Brno_HWR crops at 48 px with margins; one CPU core (OpenCV and torch single-threaded); RTX 4090 for pixel
operations. The exact commands were not recorded.

## Results

| Stage | Speed |
|---|---|
| reading and decoding records | ~2,800 lines/s per core |
| collation without augmentation | ~7,300 lines/s per core |
| collation with `printed` / `handwriting` geometry and JPEG | ~1,400 / ~1,300 lines/s per core |
| `handwriting` pixel operations, 32 lines of 48 × 700 px | ~4.4 ms per batch on the GPU |

kornia's differentiable JPEG has a fixed cost of about 9 ms per call on the GPU; libjpeg takes well under
1 ms per line.

## Conclusion

Geometry and JPEG run in the loader workers, the other pixel operations on the device. A GPU implementation
of the geometry is worth considering only if loader workers cannot keep up in real training; with 6 workers
they [do](2026_12_25_training_throughput.md).
