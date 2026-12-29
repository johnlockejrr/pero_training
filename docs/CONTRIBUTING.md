# Contributing

## Workflow

One issue → one branch → one pull request.

1. **Issue.** Every change starts from a GitHub issue that states the goal, the work and when it is done. Split an
   issue that needs more than one reviewable pull request.
2. **Branch** from the current `main`, named `<issue number>-<short-topic>`, e.g. `10-line-windows`. Do not stack
   branches: wait for the merge, or work on something independent.
3. **Work.** Code, tests and documentation change together. For an experiment, the result is a
   [report](experiments/README.md).
4. **Pull request** to `main`, one per issue. It says what changed and why, how it was checked, and what is left
   out, and contains `Closes #N`. The [checks](#checks) pass.
5. **Review** by someone other than the author; for agents, a separate session. The review ends with a verdict and
   marks each finding as blocking or not.
6. **Update.** Push fixes to the same branch and answer every finding: fixed (with the commit), or not, with the
   reason. New ideas become new issues.
7. **Merge or re-review.**
   - Ready to merge: every blocking finding is resolved, CI is green and nothing new turned up. **The maintainer
     decides each merge**; an agent reports the pull request as ready and merges only when asked to.
   - Otherwise ask for a re-review: a finding is disputed, a fix changed the design, or the update goes beyond the
     findings. Then repeat from step 6.
8. **After the merge**, delete the branch, close the issue if it is still open, and tick it in the
   [roadmap](https://github.com/michal-hradis/pero_training/issues/1).

## Setup

```bash
uv sync               # PyTorch from PyPI (CUDA build on Linux)
uv sync --extra cpu   # CPU-only PyTorch (what CI uses)
uv sync --extra cu130 # PyTorch from the CUDA 13.0 index
```

The extras only select the PyTorch build. Plain `uv run` syncs again without the extra, so use
`uv run --no-sync` afterwards.

## Checks

CI runs these on the CPU:

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
```

Some tests are skipped unless you provide:

- `PERO_OCR_PYTHON`: the Python of a pero-ocr environment, for [parity tests](export.md#testing-against-pero-ocr) (a
  separate CI job);
- `PERO_TRAINING_MODELS`: a directory of PERO OCR models (`*/ocr_engine.json`), for tests with private models;
- a GPU.

## Rules

- **The repository is public.** Never commit datasets, weights, run outputs, or paths and names that identify
  private data. Experiments read data locations from configs or environment variables outside the repository.
- **Tests are proportionate.** Contracts and numerical code get unit tests, features a small end-to-end test on
  synthetic data (`pero_training.testing`).
- **No speculative abstractions.** Add an interface when a second implementation needs it. There is one trainer, one
  data pipeline and one evaluator; model families plug into them.
- **Reused code** is recorded in [decision 0004](decisions/0004-code-reuse.md).
- **Style:** ruff with line length 110, strict mypy for `src/`. Non-ASCII text is expected in code and tests.

## Documentation

- **Guides describe what exists now**, briefly: no plans, no history, no measurements beyond the one figure a user
  needs. Plans go to issues, measurements to [experiments](experiments/README.md), old notes to
  [history](history/README.md).
- **Say it once** and link to it. A new config key gets a field description in `config.py` and a
  line in `configs/base.yaml`.
- **Every document is linked** from [the index](README.md) or its directory's `README.md`. `tests/test_docs.py`
  checks links, heading anchors and the names of dated files.
