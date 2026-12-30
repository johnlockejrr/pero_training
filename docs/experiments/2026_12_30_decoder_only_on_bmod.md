# Decoder-only and encoder–decoder on B-MOD

**Date:** 2026-12-30 · **Issue:** [#16](https://github.com/michal-hradis/pero_training/issues/16) · **PR:**
[#50](https://github.com/michal-hradis/pero_training/pull/50) (code), [#53](https://github.com/michal-hradis/pero_training/pull/53) ·
**Commit:** `e10c9f3`

## Question

Does one Transformer stack over a visual prefix and the text read printed lines as well as the encoder–decoder of
the same size and data? A clear loss means the decoder-only model stays a baseline for #15 and is not the starting
point of larger models.

## Setup

The B-MOD export of 2026-12-30: 403,744 training lines, and 52,091 validation lines from 1,888 photos. The training
settings of the [auxiliary CTC report](2026_12_29_auxiliary_ctc_loss.md): 20,000 steps, lines per batch up to 64,
`printed` augmentation, lr 3e-4 with cosine decay, one seed.

| | Encoder–decoder | Decoder-only |
|---|---|---|
| Model | the small reference model: VGG backbone (stride 8), 4 encoder and 4 decoder layers of width 256 | the same backbone, no encoder, 9 layers of width 256, bidirectional prefix attention |
| Parameters | 10.0M | 9.8M |
| Config | [encoder_decoder_plain.yaml](2026_12_30_decoder_only_on_bmod/encoder_decoder_plain.yaml) | [decoder_only.yaml](2026_12_30_decoder_only_on_bmod/decoder_only.yaml) |

- Neither model has the auxiliary CTC loss, because the decoder-only model has no encoder output to put it on. The
  encoder–decoder with it comes from the [window report](2026_12_30_window_training_on_bmod.md) (`lines` run, a
  different GPU) as a reference.
- Both runs used an RTX 4090 in bf16, one after the other.
- Evaluation used the last checkpoint on the whole validation set in bf16 (`evaluate model --precision bf16`), with
  the [comparison script](2026_12_30_decoder_only_on_bmod/compare.py).

## Results

| Model | Validation CER | WER | Exact lines | Lines of 10+ characters with CER ≥ 50% |
|---|---|---|---|---|
| Encoder–decoder | 2.22% (1.97 to 2.49) | 5.24% | 77.4% | 290 |
| Decoder-only | 2.75% (2.46 to 3.04) | 5.99% | 75.3% | 348 |
| Encoder–decoder with auxiliary CTC (reference) | 1.19% (1.03 to 1.35) | 3.49% | 83.7% | 38 |

- **Paired differences:**
  - decoder-only minus encoder–decoder: 0.53 points (0.48 to 0.59);
  - encoder–decoder minus the same model with auxiliary CTC: 1.03 (0.92 to 1.15).
  - Intervals are 95% bootstrap intervals over photos and do not cover the variation between training runs.
- **Learning curves** ([CSV](2026_12_30_decoder_only_on_bmod/learning_curves.csv), validation CER on 5,000 lines):
  - Both plain models first write text that ignores the image. The decoder-only model starts reading earlier (75%
    against 99% at step 2,000), but the curves cross three times in this one seed.
  - The encoder–decoder is ahead from step 8,000 on.
  - The model with auxiliary CTC is at 8.1% after 2,000 steps.
  - **The decoder-only model was still catching up when training stopped:**

    | Step | Encoder–decoder | Decoder-only | Gap |
    |---|---|---|---|
    | 14,000 | 2.64% | 3.65% | 1.01 |
    | 16,000 | 2.24% | 3.08% | 0.83 |
    | 18,000 | 2.07% | 2.82% | 0.75 |
    | 20,000 | 2.02% | 2.55% | 0.52 |

    In the last 2,000 steps it gained 0.27 points, the encoder–decoder 0.05. The 0.53 points are the difference at
    this training length, not a converged result.
- **Speed** of the reference presets (10.0M encoder–decoder, 9.0M decoder-only with 8 layers), with random weights on
  the RTX 4090 ([benchmark.py](2026_12_30_decoder_only_on_bmod/benchmark.py), 64 lines of 1024 px, bf16):

  | Text tokens | Training step | Peak memory in training | Greedy decoding (decoder-only with cache) |
  |---|---|---|---|
  | 60 | 90 / 87 ms | 3.2 / 3.7 GiB (+16%) | 233 / 318 ms (+36%) |
  | 250 | 92 / 87 ms | 3.9 / 4.9 GiB (+26%) | 929 / 1280 ms (+38%) |

  - Values are encoder–decoder / decoder-only.
  - Decoding at this size is bound by kernel launches, not by arithmetic. Removing the remaining per-step work from
    the cache (one-time table, preallocated caches) did not change the time. So the decoder-only model is slower
    because each token passes 8 layers instead of 4, and the numbers say nothing about an implementation with CUDA
    graphs or compilation.

## Conclusion

- **At 10M parameters and 20,000 steps the decoder-only model reads worse:** 2.75% against 2.22% CER, and it
  decodes more slowly in this implementation. It was still closing the gap when training stopped.
- **The auxiliary CTC loss matters more than the architecture.** It takes the encoder–decoder from 2.22% to 1.19%.
  The decoder-only model has no counterpart yet. A CTC head on the stack's prefix outputs would be the matching
  experiment.
- **What stays uncertain:** one seed, one size and one training length. The decoder-only model may match the
  encoder–decoder with longer training, profit more from scale, or from initialization with pretrained decoder
  weights, which #16 allows but this run did not test.
- **Next:** keep the encoder–decoder with auxiliary CTC for larger models ([#11](https://github.com/michal-hradis/pero_training/issues/11)).
  The decoder-only model remains the architecture for the Hugging Face packaging and vLLM questions of #15.
