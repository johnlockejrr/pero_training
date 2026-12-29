# Parity of the CTC export in PERO OCR 0.8.0

**Date:** 2026-12-25 · **Issue:** [#9](https://github.com/michal-hradis/pero_training/issues/9) · **PR:** [#31](https://github.com/michal-hradis/pero_training/pull/31) ·
Backfilled on 2026-12-29 from the PR and the former `docs/export.md`.

## Question

Does an exported CTC model give the same results in unmodified PERO OCR as in our evaluation?

## Setup

A CTC model fine-tuned from the universal PERO model, on the 705 validation lines of the Brno set (dataset
crops). PERO OCR 0.8.0 with torch 2.13, our environment with torch 2.14, RTX 4090.

## Results

| Inference | CER | Compared with PERO on the CPU |
|---|---|---|
| PERO OCR, CPU, its own batching | 3.80% | – |
| PERO OCR, GPU, its own batching | 3.81% | 1 line differs |
| `evaluate model ocr_engine.json` (`pero-0.8.0`, our batches) | 3.80% | 7 lines differ |
| `evaluate model` on the bundle (`native`) | 3.95% | 149 lines differ |

- **Logits:** with one line per call, PERO's equal ours to 1.0·10⁻³ on all lines (CPU, and GPU without TF32).
- **TF32:** cuDNN computes float32 convolutions in TF32 by default on Ampere and newer GPUs. PERO's logits then
  differ from exact float32 by up to about 0.5, as our own network's do. Transcripts are hardly affected.
- **Speed:** PERO ran 390 lines/s with a network file scripted on the CPU and 450 lines/s with one scripted on
  the GPU, which keeps cuDNN's weight layout (453 lines/s for PERO's universal model).

## Conclusion

- The export is faithful. The remaining differences come from batch widths, PyTorch versions and thread
  counts.
- `native` differs because the engine adds 32 px of zeros on the left, pads lines to the batch width and
  decodes the padding. The model saw no such input in training. Judge a model for deployment by PERO's
  output, not by native validation alone.
- `model.pt` should be written on a GPU.
