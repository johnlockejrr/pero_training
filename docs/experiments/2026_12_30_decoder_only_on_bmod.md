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
  encoder–decoder with it comes from the window report of [#52](https://github.com/michal-hradis/pero_training/pull/52) (`lines` run, a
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
  - Both plain models first write text that ignores the image.
  - The decoder-only model leaves that phase sooner: 9.6% against 13.8% at step 6,000.
  - The encoder–decoder is ahead from step 8,000 on, and at step 20,000 the two are at 2.02% and 2.55%.
  - The model with auxiliary CTC is at 8.1% after 2,000 steps.
- **Speed** of the reference presets (9.0M decoder-only, 8 layers), measured in [#50](https://github.com/michal-hradis/pero_training/pull/50)
  with random weights on the RTX 4090:
  - training steps take the same time;
  - the decoder-only model needs 16–26% more peak memory (60 to 250 text tokens);
  - its decoding is 29% slower even with its key/value cache, probably because each generated token passes 8 layers instead of 4.

## Conclusion

- **At 10M parameters and 20,000 steps the decoder-only model reads worse:** 2.75% against 2.22% CER, with no gain in
  speed.
- **The auxiliary CTC loss matters more than the architecture.** It takes the encoder–decoder from 2.22% to 1.19%.
  The decoder-only model has no counterpart yet. A CTC head on the stack's prefix outputs would be the matching
  experiment.
- **What stays uncertain:** one seed and one size. A decoder-only model may profit more from scale, or from
  initialization with pretrained decoder weights, which #16 allows but this run did not test.
- **Next:** keep the encoder–decoder with auxiliary CTC for larger models ([#11](https://github.com/michal-hradis/pero_training/issues/11)).
  The decoder-only model remains the architecture for the Hugging Face packaging and vLLM questions of #15.
