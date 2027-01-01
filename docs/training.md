# Training

One trainer (`pero_training.training`) trains every [model](models.md) with an explicit step loop on
[Lightning Fabric](decisions/0002-lightning-fabric.md).

```bash
# A vocabulary from the training data (JSON list of symbols; a PERO ocr_engine.json also works).
pero-training data vocabulary datasets/brno datasets/dta --split train --output vocab.json

pero-training train -c my.yaml --output runs/first               # from scratch (needs training.vocabulary)
pero-training train -c my.yaml --init model.pt --output runs/ft  # fine-tune a checkpoint
pero-training train --resume runs/first                          # continue after an interruption
pero-training evaluate model runs/first/checkpoints/best.pt datasets/brno --split test --output eval/
```

A minimal config (defaults: `configs/base.yaml`):

```yaml
augmentation: {preset: handwriting}
data:
  datasets:
    - {name: brno, path: /data/brno, weight: 1.0, validation_splits: [val]}
    - {name: dta, path: /data/dta, weight: 0.3}           # training only
  max_samples: 64
  max_pixels: 3000000
training:
  steps: 100000
  vocabulary: vocab.json
```

## Dataset mixtures

`data.datasets` combines independently prepared [datasets](datasets.md) without copying them.

- **Names:** line IDs and sources are prefixed with the dataset name (`brno/<line_id>`), and validation reports
  metrics per prefixed source. The evaluation fingerprint therefore differs from that of `evaluate model` on the
  bare dataset; the metrics do not.
- **Splits:** `train_splits` (default `[train]`) and `validation_splits` (default none) per dataset. A line selected
  for both is an error.
- **Weights:** a sample comes from dataset `d` with probability `weight[d] / Σ weight`, whatever the dataset sizes.
  Optional `source_weights: {letters: 3, registers: 1}` split a dataset by source in the same way; every source
  with training lines must be listed. A dataset with weight 0 is only validated.
- **Crop geometry** recorded in a dataset must match the run's `crop` section, margins aside, because the section is
  exported with the model. Imported line lists record none and are not checked.
- **Batches** follow [dynamic batching](datasets.md#batching). Keep `data.pool_size` well below the number of
  training lines, or every pass repeats the same batches. Lines that cannot fit a batch are excluded and reported
  at startup.
- `data.validation_lines` validates on a fixed random subset.
- **Windows:** with `data.windows.fraction`, part of the batches show several lines of a page; datasets need
  [alignments](alignment.md) for them. See [multi-line windows](windows.md#training).

## Steps

A step is one optimizer update from `training.accumulate` batches on every rank. Its objective is the mean of the
per-line losses over all feasible lines of the step, on all ranks. Uneven batches or excluded lines do not change
the weight of a line (tested against a single process).

If no line is feasible, or the gradient norm is not finite, the step changes nothing (parameters, buffers,
optimizer, learning rate) and is repeated with new data. After `training.max_skipped_steps` such steps in a row,
training writes `latest.pt` and stops with an error.

- **Optimizer:** AdamW without weight decay on biases and normalization, gradient clipping (`clip_norm`), and
  linear warmup followed by a constant, cosine or linear schedule.
- **Precision:** `auto` is `bf16-mixed` where the GPU supports it, else `32-true`. Losses always run in FP32.

## Validation, checkpoints and run directory

Every `eval_every` steps and at the end, the validation lines are [evaluated](evaluation.md). An evaluation of no
lines is an error. Checkpoints are written atomically and are ordinary [model checkpoints](models.md#checkpoints).

| File | Content |
|---|---|
| `config.yaml` | resolved config |
| `run.json` | per session: environment, command, seed, data and tokenizer fingerprints, parameter count |
| `log.jsonl` | one object per report: `{"step", "group": "train" \| "validation" \| "validation_windows", ...}` |
| `checkpoints/latest.pt` | every `checkpoint_every` steps and at the end |
| `checkpoints/best.pt` | the best validation CER |
| `validation/step_XXXXXXXX/` | `metrics.json`, `lines.jsonl`, `examples.png`; with validation windows also `windows.jsonl` |

Every `log_every` steps the log gets loss, learning rate, gradient norm, feasible, excluded and skipped counts,
throughput, data wait and GPU memory. With an [auxiliary CTC loss](models.md#auxiliary-ctc-loss) it also gets the parts
`loss_decoder` and `loss_ctc` (unweighted) and `ctc_infeasible`, the lines without a CTC term. For **ClearML**, install `pero-training[clearml]` and set
`training.clearml.enabled: true`; `offline: true` needs no server.

## Resume and fine-tuning

**`--resume RUN_DIR`** continues the same run: model, optimizer, counters and data stream. On the CPU the result is
bit-identical to an uninterrupted run; GPU kernels may cause small differences. `train --until STEP` stops early,
for time-limited jobs. Only these overrides are allowed:

- `training.steps`. The learning-rate schedule is defined over the budget, so extending it is not the same as
  starting with the longer one;
- `training.log_every`, `eval_every`, `checkpoint_every`, `max_skipped_steps`;
- `data.workers`, `training.devices`, `num_nodes`, `tf32`, `host_threads`, `clearml`, `vocabulary`, `evaluation.examples`, `run.name`,
  `run.output_dir`. Another world size gives a different data stream and a warning;
- `data.datasets[].path`. The records must have the same
  [content fingerprint](datasets.md#format).

**`--init CHECKPOINT`** starts a new run from the weights, tokenizer and `model`, `text` and `preprocessing` sections of
a checkpoint, with a fresh optimizer, schedule and data stream.

**`--init-encoder CTC_CHECKPOINT`** starts a new encoder–decoder with the
[encoder of a CTC model](models.md#encoder-from-a-ctc-model). Config and vocabulary are those of the new run.

## Fine-tuning

`training.finetune` says what a run changes of its starting model (`--init`, `--init-encoder`, or a new model).
Parameters are named as in `model.named_parameters()`: `backbone.layers.0.weight`, `encoder...`, `output` (CTC),
`decoder.embedding`, `decoder.output`, `ctc_output` (encoder–decoder). A prefix selects everything below it, and
a prefix that selects nothing is an error.

```yaml
training:
  finetune:
    freeze: [backbone]             # not trained; BatchNorm statistics in it are kept too
    lr_scale: {encoder: 0.1}       # learning rate factors; the longest matching prefix applies
    extend_vocabulary: true        # --init: add missing symbols (see below)
```

- **Freezing** removes the parameters from the optimizer. Their BatchNorm layers stay in evaluation mode, so
  the running statistics do not drift either. `run.json` reports trainable, frozen and total parameters.
- **Learning-rate factors** multiply the schedule's rate per parameter group. A factor of 0 also stops weight
  decay, but `freeze` is clearer.
- **Vocabulary extension.** With `extend_vocabulary`, `--init` appends the symbols of `training.vocabulary` that
  the checkpoint lacks, and the line separator `\n` if the run uses [windows](windows.md#training). Output layers
  and the decoder's embedding get one row per new symbol (seeded initialization); every existing row is copied,
  with special tokens (CTC blank, boundary, padding) moved behind the new symbols, so the model's outputs for the
  old symbols do not change (tested). Only appending is supported. `run.json` lists the added symbols and the
  resized parameters. Without the option, the checkpoint's vocabulary is used as it is. It is an error without
  `--init`, with nothing that could be added (no `training.vocabulary` and no windows), and when `freeze` covers a
  resized parameter, whose new rows would keep their random initialization.
- All of it is stored with the run, so `--resume` continues the same fine-tuning (the extended model is in the
  checkpoint).

### LoRA

```yaml
training:
  finetune:
    lora: {rank: 8, alpha: 16, dropout: 0.0, targets: [encoder.core.layers.*, decoder.layers.*], trainable: []}
```

The linear layers matched by `targets` (glob patterns over module names, e.g. `decoder.layers.*.feed_forward.*`)
learn a low-rank update `alpha / rank · B A` (`B` starts at zero, so training starts from the original model). Every
other original parameter is frozen, except the prefixes in `trainable` (e.g. `decoder.output`). Transformer encoders
and decoders have such layers; recurrent encoders and convolutions do not. The default targets fit encoder–decoder
models; a [decoder-only](models.md#decoder-only) model's stack is `layers.*` (`targets: [layers.*]`).

- **It needs `--init`:** adapters on a new or `--init-encoder` model would sit on random layers, so that is refused.
- **`trainable`** applies to parameters outside the adapted layers. The weights of adapted layers always stay frozen,
  so `trainable: [decoder]` trains the decoder's biases, norms and embedding, not its adapted weights.
- **With `extend_vocabulary`** the resized parameters (output layers, embedding) train in full, so the new symbols
  are learned. Such a run has no adapter-only file.
- **`freeze`** must not cover adapted layers: an adapter under a frozen prefix would still train, so the overlap is
  refused.

- **Checkpoints** store the merged weights as the model, so they evaluate, bundle and export like any other.
  Training checkpoints also keep the adapters and the original weights, so `--resume` continues exactly.
- **Adapter files** hold only the adapters and the fingerprint of the base weights:

  ```bash
  pero-training model adapter runs/lora/checkpoints/best.pt --output adapter.pt
  pero-training model apply-adapter base.pt adapter.pt --output merged.pt   # base checked by fingerprint
  ```

  A run that also trained other parameters (`trainable`, or `extend_vocabulary` rows) has no adapter-only file;
  use its checkpoint.

### Recipe: a line model into a window model

Teach an existing line model to read [windows](windows.md) with `--init`, `extend_vocabulary` and a few thousand
steps with windows in half of the batches:

```yaml
data:
  windows: {fraction: 0.5, width: 3072, validation_windows: 500}
training:
  steps: 4000
  optimizer: {lr: 0.0001}
  schedule: {type: cosine, warmup_steps: 200, min_lr_ratio: 0.05}
  finetune: {extend_vocabulary: true}
```

```bash
pero-training train -c windows_finetune.yaml --init runs/lines/checkpoints/latest.pt --output runs/windows
```

- **Full fine-tuning** (above) came close to training with windows from scratch on B-MOD: 1.12% against 0.96% window
  CER, in 4,000 steps on top of the existing line model. It kept the line CER.
- **LoRA** instead (`lora: {rank: 8, alpha: 16}`, `lr: 0.001`) trains a tenth of the parameters, at 1.48% window
  CER. It saves no memory by itself: the halved memory of both cheaper variants comes from the frozen backbone.
- **Don't freeze the backbone and the encoder together**: that reached only 2.76% window CER. Freezing only the
  backbone was not tested.

The evidence is in the [report](experiments/2026_12_31_line_to_window_finetuning_on_bmod.md).

## Distributed training

`training.devices: N` runs DDP on one node, launched by the command itself. Each rank samples its own part of the
data, and only rank 0 writes. Before validation, BatchNorm buffers are copied from rank 0, so all ranks validate the
model that is saved. Tested with two CPU processes; multi-GPU and multi-node runs are untested
([#30](https://github.com/michal-hradis/pero_training/issues/30)).

## Performance

- Prefer large batches: a step costs about the same host time whatever its size. On an RTX 4090 the CTC baseline
  trains at 415 lines/s with 32 lines per batch and 720 with 128
  ([measurements](experiments/2026_12_25_training_throughput.md)); on an RTX PRO 6000, about 590 with 64, 910
  with 128 and 1,070 with 256 ([measurements](experiments/2027_01_01_host_threads_on_a_shared_machine.md)).
- Each training process on a GPU uses `training.host_threads` (1) torch CPU threads, and each loader worker one
  (PyTorch's default for workers). More threads only spin: limiting the trainer's threads gave 7–29% more lines
  per second on a shared 64-core machine. Scale with `data.workers` instead. OpenCV's pool is not limited in the
  workers: `cv2.setNumThreads` in a forked worker can deadlock, and the limit gained nothing measurable.
- The CLI sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; without it, varying widths more than double the
  reserved GPU memory.
- On CUDA the trainer keeps the backbone in the channels-last memory format (cuDNN's convolutions would otherwise
  convert every tensor), uses the fused AdamW, and copies the small per-batch tensors without waiting for the GPU:
  together 15–21% more lines per second, with the same losses ([measurements](experiments/2026_12_31_training_throughput_on_bmod.md)).
- Training is still limited by the host: the GPU idles for about half of a step at 64 lines per batch. Code in the
  training step should keep lengths and widths on the CPU and copy them with `contracts.to_device`; reading a GPU
  value (`int(t)`, `.item()`, `.cpu()`) makes the host wait for all queued work.
- `torch.compile` and activation checkpointing are not offered: see the
  [first report](experiments/2026_12_25_training_throughput.md); compiling the backbone also gave NaN losses
  in the [second](experiments/2026_12_31_training_throughput_on_bmod.md#tried-and-not-adopted).
