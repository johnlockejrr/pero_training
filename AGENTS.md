# pero-training: start here

PyTorch framework for training line-based OCR/HTR models and exporting them to
[PERO OCR](https://github.com/DCGM/pero-ocr). This file is the entry point for coding agents; it links to
everything else. Users start at [README.md](README.md).

## Before you change anything

1. Read the issue you work on, and follow the [workflow](docs/CONTRIBUTING.md#workflow): one issue, one branch from
   `main`, one pull request, review.
2. Read the [rules](docs/CONTRIBUTING.md#rules). Most important: **the repository is public**, so never commit
   datasets, weights, run outputs or private paths.
3. Read the guide of the part you touch (table below).

What to work on next is in the [roadmap issue](https://github.com/michal-hradis/pero_training/issues/1), not in the
repository.

## Commands

```bash
uv sync --extra cpu                      # set up; without --extra cpu: the CUDA build
uv run --no-sync pytest tests/test_x.py  # the tests of what you change
uv run --no-sync ruff check . && uv run --no-sync ruff format --check . && uv run --no-sync mypy
uv run --no-sync pytest                  # everything, before you open or update a pull request
uv run --no-sync pero-training --help    # every command has --help
```

## Map

| Part | Code (`src/pero_training/`) | Guide |
|---|---|---|
| shared types, coordinate frames | `contracts.py` | [contracts](docs/design/contracts.md) |
| configuration | `config.py`, `configs/` | [configuration](docs/configuration.md) |
| PAGE XML, line crops | `prepare/` | [data preparation](docs/data-preparation.md) |
| LMDB, sampling, batching | `data/` | [datasets](docs/datasets.md) |
| CTC forced alignment | `alignment/`, `data/alignments.py` | [alignment](docs/alignment.md) |
| multi-line windows, windowed inference | `data/windows.py`, `data/window_preview.py`, `inference/` | [windows](docs/windows.md) |
| augmentation | `augment/` | [augmentation](docs/augmentation.md) |
| normalization, vocabularies, tokenizers | `text/` | [text](docs/design/text.md) |
| networks, losses, checkpoints | `models/` | [models](docs/models.md) |
| bundles, PERO engines | `models/bundle.py`, `models/pero*.py` | [export](docs/export.md) |
| step loop, resume, DDP | `training/` | [training](docs/training.md) |
| CER/WER, reports | `evaluation/` | [evaluation](docs/evaluation.md) |
| command line | `cli.py` | `--help` |
| synthetic test data | `testing/` | module docstrings |

## Where knowledge goes

| Kind | Place |
|---|---|
| current behaviour | the guide in [`docs/`](docs/README.md), updated in the same pull request as the code |
| why a design was chosen | [`docs/decisions/`](docs/README.md#decisions) |
| an experiment or benchmark | a dated report in [`docs/experiments/`](docs/experiments/README.md) |
| an audit or other historical note | a dated file in [`docs/history/`](docs/history/README.md) |
| plans, open questions, progress | GitHub issues |
