# pero-training

A PyTorch framework for training line-based OCR and handwritten text recognition (HTR) models, from
roughly 10M to 500M parameters. [PERO OCR](https://github.com/DCGM/pero-ocr) is the first inference
target: trained CTC and Transformer encoder–decoder models are meant to be exported to it unchanged.

**Status: early development.** The package skeleton, configuration, shared data contracts, line
data preparation from PAGE XML, sharded LMDB datasets with sampling and batching, augmentation,
evaluation, the CTC baseline, a small Transformer encoder–decoder, the training loop and the export of
both (inference bundles and PERO OCR engines) exist so far. The plan and progress are tracked in the [roadmap issue #1](https://github.com/michal-hradis/pero_training/issues/1).

## Installation (development)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                # PyTorch from PyPI (CUDA build on Linux)
uv sync --extra cpu    # or: CPU-only PyTorch
uv run pero-training --help
```

## Usage

```bash
uv run pero-training config check configs/base.yaml     # validate a config and print it resolved
uv run pero-training config check -o run.seed=1          # defaults with an override

# Crop lines from PAGE XML pages into a dataset (see docs/data-preparation.md).
uv run pero-training prepare page-xml pages/ --images images/ --output datasets/mine --split train=0.9,test=0.1
uv run pero-training data stats datasets/mine --validate   # statistics and validation (docs/datasets.md)
# Optional: align transcriptions to the crops with a CTC model (docs/alignment.md).
uv run pero-training data align datasets/mine --model ocr_engine.json --output datasets/mine-alignments

# Train (docs/training.md) and evaluate (docs/evaluation.md).
uv run pero-training data vocabulary datasets/mine --split train --output vocab.json
uv run pero-training train -c my.yaml --output runs/first
uv run pero-training evaluate model runs/first/checkpoints/best.pt datasets/mine --split test --output eval/

# Export for PERO OCR (docs/export.md): ocr_engine.json + TorchScript, plus the native inference bundle.
uv run pero-training model export runs/first/checkpoints/best.pt --format pero-ocr --output models/first
```

## Documentation

See [`docs/`](docs/README.md): data contracts, configuration, design decisions and contributing rules.

## License

Not selected yet (BSD-3-Clause is likely). Until a license file is added, default copyright rules apply
(the code may be viewed and forked on GitHub, but not otherwise reused).
