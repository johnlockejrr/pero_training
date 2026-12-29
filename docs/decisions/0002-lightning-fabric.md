# 0002 Lightning Fabric orchestration

**Status:** accepted (2026-12-24). Implemented by #8.

## Decision

Training uses **Lightning Fabric** for device placement, DDP launch, mixed precision, backward and
distributed checkpoint utilities, with an explicit step-based loop written in this repository. Lightning
`Trainer`/`LightningModule` are not used. Models, data and objectives are plain PyTorch.

There is one trainer. Model families provide a model and an objective; they do not get their own loops.

## Consequences

The loop stays readable and easy to change (custom samplers, variable-size batches, gradient accumulation
weighted by tokens). Fabric's automatic sampler replacement is disabled because the data pipeline provides
its own rank- and worker-aware sampling.
