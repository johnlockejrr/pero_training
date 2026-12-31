# Fine-tuning a line model into a window model on B-MOD: full, partial and LoRA

**Date:** 2026-12-31 · **Issues:** [#47](https://github.com/michal-hradis/pero_training/issues/47),
[#13](https://github.com/michal-hradis/pero_training/issues/13) · **Commit:** `aea6390` (training),
[#56](https://github.com/michal-hradis/pero_training/issues/56) (the validation fix below)

## Question

A model trained on single lines has to learn to read [windows](../windows.md) of several lines and write the line
separator `\n`, a symbol it does not have. Can fine-tuning teach it that in a fraction of the steps a model trained
with windows from scratch needs? And how do full fine-tuning, partial fine-tuning and [LoRA](../training.md#lora)
compare in accuracy, trainable parameters, memory and throughput?

## Setup

- **Base model:** the lines-only model of the [window training report](2026_12_30_window_training_on_bmod.md).
  It is the small encoder–decoder with auxiliary CTC, trained for 20,000 steps on single lines; 10.4M parameters,
  no `\n`.
- **Data:** B-MOD, as in that report.
- **Training:** each method trains for 4,000 steps from the base model (`--init`) with `extend_vocabulary`, which
  adds `\n`. Half of the batches are windows (3072 px), as in the window run. Cosine schedule with 200 warm-up
  steps, one seed.

| Method | Config | Learning rate | Trained | Trainable parameters |
|---|---|---|---|---|
| full | [full.yaml](2026_12_31_line_to_window_finetuning_on_bmod/full.yaml) | 1e-4 | everything | 10,423,875 |
| partial | [partial.yaml](2026_12_31_line_to_window_finetuning_on_bmod/partial.yaml) | 1e-4 | decoder and CTC output (backbone and encoder frozen) | 4,872,451 |
| LoRA | [lora.yaml](2026_12_31_line_to_window_finetuning_on_bmod/lora.yaml) | 1e-3 | rank 8 adapters on the encoder and decoder layers, and the resized output and embedding parameters | 994,051 |

LoRA has to train the resized parameters in full (658k of its trainable parameters), or the new symbol could not be
learned. Its checkpoints hold merged weights and evaluate like any other.

**Evaluation** uses the last checkpoints and two commands, with the same draws as the window report:
`evaluate model` on all 52,091 validation lines, and `evaluate windows` on 2,000 validation windows. Intervals are
95% bootstraps over photos. For lines the bootstrap is paired, against the base model
([compare.py](2026_12_31_line_to_window_finetuning_on_bmod/compare.py)); for windows it uses the window report's
script. The base model and the model trained with windows from scratch were evaluated the same way.

## Results

| Model | Training steps | Line CER | Change from base | Window CER | Line count correct |
|---|---|---|---|---|---|
| base (lines only) | 20,000 | 1.187% (1.032–1.354) | – | 33.09% | 0% |
| windows from scratch | 20,000 | 1.222% (1.063–1.392) | +0.035 (+0.013 to +0.059) | **0.96%** (0.79–1.15) | 99.95% |
| base + full | +4,000 | **1.170%** (1.018–1.333) | −0.017 (−0.034 to +0.001) | 1.12% (0.92–1.34) | 99.7% |
| base + partial | +4,000 | 1.215% (1.059–1.384) | +0.028 (+0.015 to +0.043) | 2.76% (2.46–3.09) | 96.1% |
| base + LoRA | +4,000 | 1.195% (1.037–1.364) | +0.008 (−0.007 to +0.026) | 1.48% (1.27–1.72) | 99.7% |

Costs of the fine-tuning step: 300 training steps per method on an idle RTX 4090, without validation.

| Method | Lines/s | Speed | Peak memory |
|---|---|---|---|
| full | 283 | 1.00× | 6.05 GB |
| partial | 397 | 1.40× | 3.04 GB |
| LoRA | 323 | 1.14× | 3.01 GB |

- **Full fine-tuning** learns windows in a fifth of the steps: 1.12% window CER, against 0.96% for 20,000 steps
  from scratch, and the line count is right in 99.7% of the windows. Its line CER does not get worse; if anything,
  it is slightly better than the base model's. Training with windows from scratch costs 0.035 points of line CER.
- **Freezing the backbone and the encoder** fails at windows: 2.76% CER, and 3.9% of the windows have the wrong
  number of lines. To find the line boundaries, the encoder itself has to change. A decoder-only update is not
  enough. Line CER also worsens by 0.028 points.
- **LoRA** gets close to full fine-tuning: 1.48% on windows, the same line counts, and line CER unchanged. It trains
  a tenth of the parameters with half of the memory. It is slower than partial training because the adapters add
  computation to every adapted layer.
- **Memory** halves both for partial fine-tuning and LoRA: neither keeps gradients or optimizer state for the
  frozen weights. Speed gains are smaller, since the model is small and its training steps are limited by kernel
  launches.

**Validation during training was wrong for windows.** Window validation in these runs ran with dropout on: the
trainer restored training mode before it (fixed in [#57](https://github.com/michal-hradis/pero_training/pull/57)).
It reported 1.79% (full), 5.62% (partial) and 2.38% (LoRA) at step 4,000, well above the evaluations in the table.
Window validation in earlier reports was affected in the same way. Line validation and the evaluation commands were
not. [learning_curves.csv](2026_12_31_line_to_window_finetuning_on_bmod/learning_curves.csv) keeps both curves, with
the window column labelled `window_cer_with_dropout`.

## Conclusion

To turn a line model into a window model, **fine-tune it fully** with `extend_vocabulary` for a few thousand steps.
That matches a model trained with windows from scratch at a fifth of the cost, and keeps the line accuracy.
- **LoRA** is the choice when memory is short or many adapted models have to be kept, at about a third more window
  errors.
- **Don't freeze the encoder** for a task that changes what the model must see.

The recipe is in [training.md](../training.md#recipe-a-line-model-into-a-window-model).

## Limitations

- One base model, one seed, one printed dataset, and 4,000 steps per method.
- Learning rates were set once, not tuned per method. LoRA used 10 times the rate, as is usual for adapters.
- Training ran on a shared, overloaded GPU server; the throughput comes from separate 300-step runs on an idle GPU.
