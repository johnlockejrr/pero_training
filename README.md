# pero-training

A PyTorch framework for training line-based OCR and handwritten text recognition (HTR) models, from roughly 10M to
500M parameters. Trained models can be exported to the unmodified [PERO OCR](https://github.com/DCGM/pero-ocr).

**Status: early development.** Data preparation, training, evaluation and export work end to end:

- **CTC** is the usable model.
- **The Transformer encoder–decoder** trains and exports, but does
  [not yet read real handwriting](docs/models.md#encoderdecoder) when trained from scratch.
- Multi-GPU training is [untested on real hardware](https://github.com/michal-hradis/pero_training/issues/30).

The [roadmap](https://github.com/michal-hradis/pero_training/issues/1) lists what comes next.

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                # PyTorch from PyPI (CUDA build on Linux)
uv sync --extra cpu    # or: CPU-only PyTorch
```

Run commands with `uv run --no-sync`: plain `uv run` syncs again without the extra and replaces the CPU build.

## Usage

```bash
# 1. Crop lines from PAGE XML pages into a dataset, and check it.
uv run --no-sync pero-training prepare page-xml pages/ --images images/ --output datasets/mine --split train=0.8,val=0.1,test=0.1
uv run --no-sync pero-training data stats datasets/mine --validate

# 2. Train (my.yaml: see docs/training.md) and evaluate.
uv run --no-sync pero-training data vocabulary datasets/mine --split train --output vocab.json
uv run --no-sync pero-training train -c my.yaml --output runs/first
uv run --no-sync pero-training evaluate model runs/first/checkpoints/best.pt datasets/mine --split test --output eval/

# 3. Export for PERO OCR (needs a Python with torch < 2.16, see docs/export.md).
uv run --no-sync pero-training model export runs/first/checkpoints/best.pt --format pero-ocr --output models/first \
    --python /path/to/pero-env/bin/python
```

Guides: [data preparation](docs/data-preparation.md), [training](docs/training.md),
[evaluation](docs/evaluation.md), [export](docs/export.md), and [all documentation](docs/README.md).

## Contributing

See [CONTRIBUTING](docs/CONTRIBUTING.md). Coding agents start at [AGENTS.md](AGENTS.md).

## License

Not selected yet (BSD-3-Clause is likely). Until a license file is added, default copyright rules apply: the code may
be viewed and forked on GitHub, but not otherwise reused.
