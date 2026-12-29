# Auxiliary CTC loss for the encoder–decoder

**Date:** 2026-12-29 · **Issue:** [#39](https://github.com/michal-hradis/pero_training/issues/39) · **PR:** [#42](https://github.com/michal-hradis/pero_training/pull/42) ·
**Commit:** the code of this PR; the plain B-MOD model with `341b74a`

## Question

The small encoder–decoder stayed at [about 89% CER](2026_12_25_encoder_decoder_from_scratch.md) on its own Brno training
lines. Does a CTC loss on the encoder fix that, and does it help with much more data? The answer decides
whether to scale the model up.

## Setup

The small reference model (10.0M parameters, 10.4M with the CTC head), trained from scratch with and without
`model.auxiliary_ctc: {weight: 0.3}`. Nothing else differs within a pair. One seed; the weight was not tuned.

| | Brno handwriting | B-MOD (phone photos of printed pages) |
|---|---|---|
| Training lines | 3,710 | 388,018 |
| Validation lines | 705 | 50,342 |
| Steps, lines per batch | 12,000 of 32 | 20,000 of up to 64 |
| Augmentation | `handwriting` | `printed` |
| Config | [brno.yaml](2026_12_29_auxiliary_ctc_loss/brno.yaml) | [bmod.yaml](2026_12_29_auxiliary_ctc_loss/bmod.yaml) |

For the plain models, remove `auxiliary_ctc`. Training CER is measured on 699 (Brno) and 2,123 (B-MOD) training
lines, always with the last checkpoint. The B-MOD data, the CTC baseline and the comparison script are those
of the [B-MOD baselines](2026_12_29_bmod_ctc_and_encoder_decoder_baselines.md). RTX PRO 6000 Max-Q, bf16.

```bash
pero-training train -c brno.yaml --output runs/brno_auxiliary
pero-training train -c bmod.yaml --output runs/bmod_auxiliary
pero-training evaluate model runs/bmod_auxiliary/checkpoints/latest.pt bmod-valid --precision bf16 --output eval/auxiliary
```

## Results

**Brno**, CER on training / validation lines:

| Step | Plain | Auxiliary CTC |
|---|---|---|
| 1,000 | 97.6 / 95.9% | 57.4 / 59.5% |
| 2,000 | 87.8 / 88.3% | 11.9 / 19.5% |
| 5,000 | 89.2 / 90.3% | 1.0 / 12.6% |
| 8,000 | 23.8 / 53.6% | 0.3 / 11.5% |
| 12,000 | 4.2 / 40.4% | 0.2 / 10.6% |

**B-MOD:**

| Model | Training CER | Validation CER | Easy | Medium | Hard | WER | Exact lines |
|---|---|---|---|---|---|---|---|
| Plain | 1.58% | 2.11% (1.86 to 2.36) | 0.22% | 4.42% | 30.66% | 5.08% | 78.3% |
| Auxiliary CTC | 0.87% | 1.17% (1.02 to 1.33) | 0.09% | 2.24% | 19.65% | 3.43% | 83.9% |
| CTC baseline (17.1M parameters) | 0.83% | 1.09% (0.95 to 1.24) | 0.08% | 2.12% | 18.17% | 3.96% | 83.0% |

- Paired differences in validation CER: plain − auxiliary 0.94 points (0.84 to 1.04); auxiliary − CTC baseline 0.08
  (0.05 to 0.11). Intervals are 95% bootstrap intervals over photos and do not cover the variation between
  training runs.
- Lines of at least 10 characters with CER of at least 50%: 219 plain, 43 auxiliary, 9 CTC baseline.
- Lines without a CTC term, because stride 8 leaves too few visual tokens for the text: 439 of the 384,000 lines drawn in
  training on Brno (0.1%), none on B-MOD.
- Training speed, each model alone on the GPU: 623 lines/s plain, 535 with the auxiliary loss.

[Learning curves of all four runs](2026_12_29_auxiliary_ctc_loss/learning_curves.csv).

**Export:** the PERO engine exported from the Brno model with the auxiliary loss (torch 2.9.1, CPU) reads all 705
validation lines exactly like the native model in the same input layout (`pero-0.8.0`).

**A few lines are no test of the failure:** on 75 Brno lines both variants reach 0% training CER.

## Conclusion

- **The loss fixes the failure on Brno.** The model reads its training lines after 2,000 to 3,000 steps. The plain model
  needed more than 5,000 and then generalized poorly.
- The plain model did start to read here, unlike in the run of 2026-12-25, whose settings were not all recorded.
  So the 89% was not reproduced as a final result, only as a phase.
- **It also helps with much data:** on B-MOD it nearly halves the CER and brings the model close to the larger CTC
  baseline, with a lower WER and more exact lines.
- **Scaling up the Transformer is worth trying, with the auxiliary loss.** Training and validation CER are close on B-MOD, so
  overfitting is not the limit there. On Brno the limit is the amount of data (0.2% against 10.6%), which a larger
  model does not solve.
- Uncertain: the variation between seeds, the best weight, and `--init-encoder`, which is tested but was not used in
  these runs.
- Next: larger models in [#11](https://github.com/michal-hradis/pero_training/issues/11).
