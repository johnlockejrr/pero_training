# pero-training

A PyTorch framework for training line-based OCR and handwritten text recognition (HTR) models, from
roughly 10M to 500M parameters. [PERO OCR](https://github.com/DCGM/pero-ocr) is the first inference
target: trained CTC and Transformer encoder–decoder models are meant to be exported to it unchanged.

**Status: early development.** The package skeleton, configuration, shared data contracts, line
data preparation from PAGE XML and sharded LMDB datasets with sampling and batching exist so far. The plan and progress are tracked in the [roadmap issue #1](https://github.com/michal-hradis/pero_training/issues/1).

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
```

Training, evaluation and export commands are added as they are implemented.

## Documentation

See [`docs/`](docs/README.md): data contracts, configuration, design decisions and contributing rules.

## License

Not selected yet (BSD-3-Clause is likely). Until a license file is added, default copyright rules apply
(the code may be viewed and forked on GitHub, but not otherwise reused).
