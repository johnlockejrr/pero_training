# CTC and encoder–decoder baselines on B-MOD

**Date:** 2026-12-29 · **Issue:** [#38](https://github.com/michal-hradis/pero_training/issues/38) · **PR:** [#41](https://github.com/michal-hradis/pero_training/pull/41) · **Commit:** `341b74a`

## Question

Does the small encoder–decoder learn from real images when it has enough data? On 3,710 Brno handwriting lines
it had stayed at [about 89% CER](2026_12_25_encoder_decoder_from_scratch.md). If it fails here too, the problem is not
the amount of data.

## Setup

**Data.** B-MOD (Brno Mobile OCR): phone photos of printed pages, mostly English scientific papers, many of them
blurred or badly lit. The split is the official one (Zenodo record 15310982); the official test set was not used.
Every line is labelled easy, medium or hard by the errors of the authors' own network, which was trained on the
whole dataset: easy lines are those it read without error, hard ones those with a CER of 20% or more
([paper](https://arxiv.org/abs/1907.01307), Sec. III.F). Low CER on easy lines is therefore partly by construction.

| | Training | Validation |
|---|---|---|
| Photos | 15,076 | 1,887 |
| Lines | 388,018 | 50,342 |
| Easy / medium / hard lines | 282,492 / 90,267 / 15,259 | 37,258 / 11,379 / 1,705 |
| Mean line | 57 characters, 1,099 × 48 px | 57 characters, 1,102 × 48 px |

- **No overlap:** the authors split the data by source page (Sec. III.F). No photo is in two splits, and only one text of
  at least 35 characters is in both training and validation: the header of a conference proceedings.
- **Missing lines:** the copy of the PAGE XML used here has 495,489 lines, the official lists 515,400. So 15,726 listed
  training lines (3.9%) and 1,749 validation lines (3.4%) are left out: 3.5% of the easy training lines, 5.2% of the
  medium and 3.2% of the hard ones. 752 of the 19,725 photos have no lines in the XML and are on no list.
  The [glyph alignment experiment](2026_12_29_page_glyph_alignment_on_bmod.md) used another version
  (`page_xml_fixed`) with all 515,400 lines.
- Default crop with margins of 0.25 (vertical) and 0.125 (horizontal). No line was skipped.

**Models**

| | CTC | Encoder–decoder |
|---|---|---|
| Config | [ctc.yaml](2026_12_29_bmod_ctc_and_encoder_decoder_baselines/ctc.yaml): the default, `VGG_LSTM_B64_L17_S4_CB4` | [encoder_decoder.yaml](2026_12_29_bmod_ctc_and_encoder_decoder_baselines/encoder_decoder.yaml): the small reference model |
| Backbone | VGG, 9 convolutions, 64 to 512 channels, stride 4 | VGG, 8 convolutions, 64 to 256 channels, stride 8 |
| Encoder | bidirectional LSTM at 3 scales, hidden size 256 | Transformer, 4 layers of width 256 |
| Output | CTC | autoregressive Transformer decoder, 4 layers of width 256 |
| Parameters | 17.1M | 10.0M |

The **universal model** is the PERO OCR production model `universal.ctc.2025-03-19`: the CTC architecture
trained for 1.4M steps, mostly on historical prints and handwriting. It is evaluated as it is and used to
initialize the fine-tuned model. All models use its vocabulary of 511 characters.

**Training.** 20,000 steps (about 3 epochs) of up to 64 lines or 6M pixels, AdamW at 3e-4 (fine-tuning: 1e-4),
1,000 warmup steps, cosine decay to 5%, `printed` augmentation, bf16, one seed. RTX PRO 6000 Max-Q, 1.6 to 2.1 hours
per model while sharing the GPU.

```bash
python prepare_bmod.py lists page_xml bmod-xml                        # line IDs, official split, checks
pero-training prepare page-xml bmod-xml/train --split train=1.0 ...   # likewise valid
pero-training train -c ctc.yaml --output runs/ctc
pero-training train -c ctc.yaml -o training.optimizer.lr=0.0001 --init universal.pt --output runs/ctc_finetune
pero-training train -c encoder_decoder.yaml --output runs/encoder_decoder
pero-training evaluate model runs/ctc/checkpoints/latest.pt bmod-valid --precision bf16 --output eval/ctc
python compare.py bmod-xml/difficulty.tsv ctc=eval/ctc encoder_decoder=eval/encoder_decoder
```

Scripts: [prepare_bmod.py](2026_12_29_bmod_ctc_and_encoder_decoder_baselines/prepare_bmod.py),
[compare.py](2026_12_29_bmod_ctc_and_encoder_decoder_baselines/compare.py),
[sharpness.py](2026_12_29_bmod_ctc_and_encoder_decoder_baselines/sharpness.py).

**Evaluation.** The last checkpoint, not the best one. Training CER is measured on 2,123 lines from 80 training
photos. Intervals are 95% bootstrap intervals over photos; they do not cover the variation between training
runs.

## Results

| Model | Training CER | Validation CER | Easy | Medium | Hard | WER | Exact lines |
|---|---|---|---|---|---|---|---|
| Universal, not fine-tuned | 18.88% | 19.80% (18.33 to 21.16) | 9.04% | 45.42% | 83.75% | 36.39% | 36.7% |
| CTC, fine-tuned from it | 1.00% | 1.23% (1.07 to 1.39) | 0.09% | 2.46% | 19.71% | 4.30% | 81.7% |
| CTC, from scratch | 0.83% | 1.09% (0.95 to 1.24) | 0.08% | 2.12% | 18.17% | 3.96% | 83.0% |
| Encoder–decoder, from scratch | 1.58% | 2.11% (1.86 to 2.36) | 0.22% | 4.42% | 30.66% | 5.08% | 78.3% |

Paired differences in validation CER: encoder–decoder − CTC from scratch 1.01 points (0.90 to 1.13);
fine-tuned − from scratch 0.14 (0.11 to 0.17).

**Learning curves:** CER on the training lines / on 2,051 validation lines from 80 photos
([all steps](2026_12_29_bmod_ctc_and_encoder_decoder_baselines/learning_curves.csv)).

| Step | CTC, fine-tuned | CTC, from scratch | Encoder–decoder |
|---|---|---|---|
| 1,000 | 5.1 / 3.9% | 100 / 100% | 79.8 / 78.5% |
| 2,000 | 3.6 / 2.9% | 5.0 / 4.2% | 93.2 / 93.6% |
| 3,000 | 2.8 / 2.4% | 3.3 / 2.8% | 19.2 / 17.2% |
| 5,000 | 2.2 / 1.8% | 2.5 / 2.0% | 6.5 / 5.6% |
| 10,000 | 1.5 / 1.3% | 1.7 / 1.4% | 3.0 / 2.8% |
| 20,000 | 1.0 / 1.0% | 0.8 / 0.9% | 1.6 / 1.6% |

**Training speed**, each model alone on the GPU, steps 100 to 200: CTC 345 lines/s, encoder–decoder 623.

**Why the universal model does badly.** It fails on blurred photos, not everywhere. The median photo has 3.9%
CER, but the worst 30% have at least 20%. On 400 random photos, CER follows the sharpness of the line
crops (Spearman −0.75) and hardly the line height in the photo (−0.12):

| Photos by sharpness | Median CER per photo |
|---|---|
| Blurriest quarter | 50.2% |
| Second quarter | 9.3% |
| Third quarter | 1.5% |
| Sharpest quarter | 0.5% |

Import and input processing are not the cause: the same checkpoint has 4.3% CER on the Brno validation lines,
and the `pero-0.8.0` preset changes little (14.6% against 15.0% on the 2,051 validation lines).

## Conclusion

- **The encoder–decoder learns from real images** given enough data. It starts to read between steps 2,000 and
  3,000, and ends with about twice the CER of the CTC model, which has 1.7 times as many parameters.
- Training and validation CER are close for all models, so none is limited by overfitting here. Most
  remaining errors are on medium and hard lines.
- Fine-tuning helps only early. It used a lower learning rate, so its final result does not isolate the effect
  of the initialization.
- The universal model probably saw few blurred phone photos. Its training logs do not name B-MOD, but the full
  list of its training data was not available, so B-MOD in its training data cannot be ruled out.
- One seed per model: small differences, such as 0.14 points between the CTC models, may not repeat.
- Next: help the encoder read from the start with an auxiliary CTC loss, on the same split
  ([#39](https://github.com/michal-hradis/pero_training/issues/39)).
