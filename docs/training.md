# Training

One trainer (`pero_training.training`) trains every model: an explicit step loop on
[Lightning Fabric](decisions/0002-lightning-fabric.md), which provides device placement, DDP launch, mixed
precision and backward. Models, data and objectives are plain PyTorch. `model.type` selects the model
family and its objective ([models](models.md)): `ctc` (the CTC loss) or `encoder_decoder`
(teacher-forced cross-entropy).

## Quick start

```bash
# A vocabulary from the training data (a JSON list of symbols; a PERO ocr_engine.json also works).
pero-training data vocabulary datasets/brno datasets/dta --split train --output vocab.json

pero-training train -c my.yaml --output runs/first            # from scratch (needs training.vocabulary)
pero-training train -c my.yaml --init model.pt --output runs/ft  # warm start from a checkpoint
pero-training train --resume runs/first                          # continue after an interruption
pero-training train --resume runs/first -o training.steps=200000 # ... or with a longer budget

pero-training evaluate model runs/first/checkpoints/best.pt datasets/brno --split test --output eval/
```

A minimal config (everything else has defaults, see `configs/base.yaml`):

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

## Data: virtual dataset mixtures

`data.datasets` lists independently prepared [LMDB datasets](datasets.md). They are combined by a
`DatasetMixture` view: nothing is merged, copied or re-encoded. Index columns are concatenated in memory
(a few bytes per line) and records are read lazily from the member datasets.

- **Line IDs and sources are qualified** by the dataset name: `brno/<line_id>`, `brno/<source>`. IDs are
  therefore unique across datasets, and validation reports metrics per qualified source. Because of the
  qualification, the fingerprint of a validation differs from that of `evaluate model` on the bare
  dataset (the metrics do not).
- **Crop geometry**: the run's `crop` section is stored with the model and defines inference cropping
  (see [export](export.md)). Every dataset that records crop settings must therefore match it,
  including the cropper version (margins aside); a mismatch is an error. Converted datasets are
  checked through their source settings.
- **Splits** are chosen per dataset: `train_splits` (default `[train]`) and `validation_splits`
  (default none). Unknown split names are errors; a line selected for both is an error.
- **Weights**: a training sample comes from dataset `d` with probability `weight[d] / Σ weight`,
  regardless of dataset sizes. Optional `source_weights` (by the source names stored in the dataset)
  split a dataset further: within `d`, a sample comes from source `s` with probability
  `source_weights[s] / Σ source_weights` (sources of `d` with training lines). Every such source must be
  listed, and weights of sources without training lines are errors. Without `source_weights` the dataset
  is drawn from as a whole. Within a dataset (or source), samples are drawn without replacement, one
  permutation per pass, partitioned between ranks (`data.replacement: true` draws with replacement). A
  dataset with weight 0 is not trained on, but may still be validated. There are no per-line weights.

  ```yaml
  - {name: archive, path: /data/archive, weight: 2.0, source_weights: {letters: 3, registers: 1}}
  ```
- **Batches** are formed by [dynamic batching](datasets.md): pools of `data.pool_size` samples sorted by
  width, cut by `max_samples`, `max_pixels` and `max_target_length` (padded sizes) and emitted in random
  order. The pixel limit includes the headroom of geometric augmentation. Lines that cannot fit a batch
  alone are excluded and reported at startup.
- Keep `pool_size` well below the number of training lines: when a pool holds the whole dataset, every
  pass yields the same batches (only their order changes), which slows down learning on tiny datasets.
- `data.validation_lines` validates on a fixed random subset (drawn from the run seed).

Everything is deterministic given the seed, the rank and the world size; see
[resume](#resume-warm-start-and-reproducibility).

## Steps and the objective

A **step** is one optimizer update. It consumes `training.accumulate` batches on every rank. The step
objective is the mean of the per-line losses (for CTC: loss divided by target length; for
encoder–decoders: the mean token cross-entropy of the line) over all
**feasible** lines of the step, on all ranks and in all microbatches:

```
loss = Σ_ranks Σ_microbatches Σ_feasible lines ℓ_i  /  N_feasible (global)
```

Each microbatch backpropagates the *sum* of its terms; gradients are accumulated locally, averaged over
ranks by DDP on the last microbatch, then multiplied by `world_size / N_feasible`. The result is the
gradient of a single-process mean over the same lines: variable batch sizes, uneven numbers of excluded
lines per rank and the split into microbatches do not change the weighting of a line (tested against a
single-process reference). Future objectives (multi-objective, window crops) provide the same
`(sum, count)` pair.

Lines that cannot be aligned to their frames are **excluded** and counted (`excluded` in the log).
A step **does not update** the model when no line is feasible on any rank (`no_feasible_lines`) or when
the gradient norm is not finite (`non_finite_gradient`): parameters, buffers (BatchNorm running
statistics changed by the forward passes are restored from a snapshot taken before the step), optimizer
state, AdamW weight decay and the learning-rate step are left untouched, and the step is repeated with new data. All ranks take the same
decision, because it is based on all-reduced counts and synchronized gradients, and all ranks run the
same forward/backward passes and collectives in every step, also when their batches have no feasible
line or no valid frame. Training stops with an error (after writing `latest.pt`) after
`training.max_skipped_steps` consecutive steps without an update.

**Optimization**: AdamW (`training.optimizer`; no weight decay on biases and normalization parameters),
gradient norm clipping (`training.clip_norm`), and a learning rate with linear warmup followed by
constant, cosine or linear decay to `min_lr_ratio · lr` at `training.steps` (`training.schedule`).

**Precision**: `training.precision: auto` uses `bf16-mixed` on GPUs that support it and `32-true`
otherwise. The CTC and cross-entropy losses and their reductions run in FP32 regardless. `training.tf32` allows TF32 matrix
multiplications on GPUs.

## Validation and checkpoints

Every `training.eval_every` steps (and at the end), the validation lines are evaluated with the shared
[evaluator](evaluation.md): each rank evaluates a disjoint part with the underlying model (not the DDP
wrapper, so ranks with different numbers of batches, or none, need no collectives), and results are
gathered without duplicates. An evaluation in which no line could be evaluated is an error, not a result.
Results go to `validation/step_XXXXXXXX/` (`metrics.json`, `lines.jsonl`, `examples.png`).

Checkpoints are written atomically by rank 0:

- `checkpoints/latest.pt` every `training.checkpoint_every` steps and at the end;
- `checkpoints/best.pt` whenever the validation CER improves.

Both are ordinary [model checkpoints](models.md) (usable by `evaluate model`) with a `training` entry:
optimizer state, step counters (`step`, `attempts`, `skipped`), the best CER, and the data and tokenizer
fingerprints.

## Run directory

| File | Content |
|---|---|
| `config.yaml` | The resolved config (rewritten on resume with the overrides then given). |
| `run.json` | One entry per session: environment (versions, device, precision, allocator, command), seed, start step, warm-start checkpoint, data description and fingerprint, tokenizer fingerprint, parameter count. |
| `log.jsonl` | One object per report: `{"step", "group": "train" \| "validation", ...values}`. |
| `checkpoints/` | `latest.pt`, `best.pt`. |
| `validation/` | Evaluation results per validation step. |

## Resume, warm start and reproducibility

`--resume RUN_DIR` restores the model, the optimizer, the step counters and the data position from
`latest.pt`, using the run's `config.yaml`. The batch stream of each rank continues where it stopped
(consumed batches are skipped using the index only, without reading records); record and pixel
augmentation are seeded by batch number and dropout is reseeded every step from the seed, the rank and
the step number. On the CPU an interrupted and resumed run is bit-identical to an uninterrupted one with
the same budget (tested with the interruption in the learning-rate decay); on GPUs nondeterministic
kernels may cause small differences. `train --until STEP` stops after a step and writes `latest.pt`
(e.g. for time-limited jobs); `--resume` continues the same run.

A resumed run continues the same data stream, objective, optimizer and validation, so `-o` overrides on
resume are limited to:

- the step budget `training.steps`. Extending it continues training, but the learning-rate schedule
  is defined over the budget: from the resumed step on, the decay follows the new budget, so the result is
  not identical to a run started with the longer budget;
- intervals and limits: `training.log_every`, `eval_every`, `checkpoint_every`, `max_skipped_steps`;
- resources and services: `data.workers`, `training.devices`, `training.num_nodes`, `training.tf32`,
  `training.clearml`, `evaluation.examples`, `run.name`, `run.output_dir`, `training.vocabulary`;
- dataset locations (`data.datasets[].path`): the contents are verified by the datasets' content
  fingerprints (see [datasets](datasets.md)), so moved or copied datasets resume and rebuilt datasets
  with different records are refused.

Any other change (seed, splits, weights, batching, augmentation, optimizer, schedule, precision,
validation subset, model, text) is an error naming the changed keys; start a new run (with `--init`) for
those. Resuming with another world size works with a warning, but does not continue the same stream.

`--init CHECKPOINT` is a warm start (fine-tuning): it takes the weights, the tokenizer and the `model`,
`text` and `preprocessing` sections of the checkpoint (they define what the weights mean); optimizer,
schedule and data position start fresh.

## Distributed training

`training.devices: N` (and `training.num_nodes`) runs DDP: `pero-training train` launches its own
processes on one node (tested with two CPU processes; multi-GPU and multi-node runs, for which Fabric
also accepts `torchrun` or cluster launchers, have not been tested yet, see #30). Fabric's automatic
sampler replacement is not used: each rank builds its own sampler (see [datasets](datasets.md)). Only
rank 0 reports and writes files.

DDP broadcasts BatchNorm running statistics from rank 0 at the start of each training forward pass, so
after the last one the ranks' statistics differ. Before validation (and so before checkpoints written
after it) the buffers of rank 0 are copied to all ranks: every rank validates the model that is saved.

## Reporting

Every `training.log_every` steps, rank 0 prints one line and appends to `log.jsonl`: loss, learning rate,
gradient norm, feasible and excluded lines, skipped steps, lines/pixels/tokens per second (all ranks),
seconds per step, the fraction of time spent waiting for data (maximum over ranks) and, on GPUs, peak
allocated and reserved memory in GB (maximum over ranks).

**ClearML** (optional): `pip install 'pero-training[clearml]'` and set `training.clearml.enabled: true`.
The task gets the resolved config, all scalars, the validation example collages and the console output
(which includes the paths of saved checkpoints). No ClearML server or
login is needed for training; `training.clearml.offline: true` records the task locally.

## Performance

Measured on one RTX 4090 with the PERO-size CTC baseline (17.1M parameters), BF16, Brno handwriting lines
(48 px, mean width about 450 px), without augmentation:

| Batch (`max_samples` / `max_pixels`) | Lines/s | Step | Peak allocated / reserved |
|---|---|---|---|
| 32 / 1.5M | 415 | 77 ms | 1.8 / 1.9 GB |
| 64 / 3M | 587 | 109 ms | 3.3 / 3.4 GB |
| 128 / 6M | 720 | 178 ms | 6.3 / 6.5 GB |

- Small batches are limited by CPU kernel launches, mostly of the cuDNN recurrent layers (the GPU was
  busy about 45 % of the time at batch 32). Larger batches amortize this; prefer them.
- Packed sequences in the recurrent encoder cost about 9 % of throughput at batch 32 (compared with
  running the RNN over padding). They are kept because they make a line's encoding independent of its
  batch.
- Device synchronizations (sequence lengths, feasibility counts, the gradient norm) take about 7 % of the
  CPU time of a step; not worth restructuring while launches dominate.
- The CLI's default `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` matters in training too: without
  it the batch-64 run reserved 7.8 GB for the same 3.3 GB allocated.
- Data loading with 6 workers kept the data wait below 1 % (JPEG crops, handwriting augmentation).

`torch.compile` is not offered: a trial with dynamic shapes recompiled for many batch widths and produced
non-finite gradients in most steps. Activation checkpointing is not implemented: memory is not the limit
for the baseline.
