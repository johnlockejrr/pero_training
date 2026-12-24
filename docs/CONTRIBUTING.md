# Contributing

## Setup

```bash
uv sync               # PyTorch from PyPI (CUDA build on Linux)
uv sync --extra cpu   # CPU-only PyTorch (what CI uses)
uv sync --extra cu130 # PyTorch from the CUDA 13.0 index
```

The `cpu`/`cu130` extras only select which PyTorch build `uv` installs in the development environment;
they add no functionality. Users installing the package with pip choose their PyTorch build themselves.

After `uv sync --extra cpu`, plain `uv run` re-syncs without the extra; use `uv run --no-sync` or repeat the
extra (`uv run --extra cpu ...`).

## Checks

Every pull request must pass the same checks as CI:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Some tests use private resources when they are available locally and are skipped otherwise:

- `PERO_TRAINING_MODELS`: a directory of PERO OCR models (`*/ocr_engine.json`), e.g.
  `PERO_TRAINING_MODELS=../models uv run pytest`.

## Rules

- **The repository is public.** Never commit datasets, model weights, run outputs, or paths and names that
  identify private data. Tests use small synthetic fixtures (`pero_training.testing`). Experiments on
  private data read their locations from configs or environment variables outside the repository.
- **One issue, one reviewable change.** Keep pull requests focused; reference the issue they implement.
- **Tests are proportionate**: contracts and numerical code get unit tests; features get a small
  end-to-end test on synthetic data where applicable. Public CI runs on CPU only.
- **Documentation follows the code**: a change updates the document in `docs/` that describes it. New
  config keys are documented in the config models (field descriptions) and in
  [configuration.md](configuration.md) when they change semantics.
- **No speculative abstractions**: add an interface when the second concrete implementation needs it.
  There is one trainer, one data pipeline and one evaluator; model families plug into them.
- **Code reuse**: record where reused code comes from in [decisions/0004](decisions/0004-code-reuse.md).
- **Style**: ruff (lint and format, line length 110), strict mypy for `src/`. Non-ASCII text is fine and
  expected in code and tests.
