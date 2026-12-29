# Documentation audit

**Date:** 2026-12-29 · **Issue:** [#36](https://github.com/michal-hradis/pero_training/issues/36) ·
**Audited:** `main` at `341b74a`

All 18 Markdown files (18,900 words) were read and compared with the code, the CLI and the pull requests they came
from.

## Findings and what was done

| Finding | Action |
|---|---|
| No entry point for agents. The only instructions were in `docs/CONTRIBUTING.md`, which described no workflow. | Added `AGENTS.md` (`CLAUDE.md` imports it), the workflow in `docs/CONTRIBUTING.md` and a pull request template. |
| Measurements were spread over six guides, mostly without dates, and some existed only in pull requests. | Moved to ten dated reports in `docs/experiments/`. |
| Guides mixed usage with implementation details, test descriptions and arguments for past choices. | Rewrote the nine guides, from about 15,400 to about 6,100 words. |
| The index repeated a summary of every document. | Replaced by a short grouped index. |
| Nothing checked links or names. | Added `tests/test_docs.py`. |

Stale or wrong statements that were corrected:

- `augmentation.md` said the training loop "must check" CTC feasibility after augmentation; it does since #29.
- `configuration.md` announced a future export section; export has no config section.
- `contracts.md` attributed finished parts to the issues that were to build them (#4, #5, #18).
- `configs/base.yaml` did not list the `transformer` encoder.
- The two alignment runs gave different speeds (640 lines/s in the pull request, 620 in the guide). The report uses
  the later one, measured after the review fixes.

## What the backfilled reports lack

The ten reports were written afterwards from the guides and pull requests. Exact commands, configs and seeds were
mostly not recorded, so the training runs cannot be repeated exactly. No numbers were measured again.

## Not changed

- The decision records keep their content; their dates are now exact, taken from the git history.
- Guides kept their paths, because docstrings, CLI help and issues refer to them.
