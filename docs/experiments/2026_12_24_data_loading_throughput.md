# Data loading throughput and memory

**Date:** 2026-12-24 · **Issue:** [#2](https://github.com/michal-hradis/pero_training/issues/2) · **PR:** [#23](https://github.com/michal-hradis/pero_training/pull/23) ·
Backfilled on 2026-12-29 from the PR and the former `docs/datasets.md`.

## Question

Can sharded LMDB with a memory-mapped index feed training, and does memory stay bounded at 10M lines?

## Setup

Ryzen 5 2600X (6 cores, 12 threads), datasets on a local SATA SSD, batches of 32 training lines, 48 px JPEG
crops, one shard per dataset, two runs per row unless noted.

- Records: `pero-training data benchmark`, with `--cold` for the cold cache.
- Index: `benchmarks/synthetic_index.py --lines 10000000`: 10M samples with source weights, filtering of
  samples that do not fit alone, and pools of 4,096.

| Dataset (handwriting) | Lines (train) | Size |
|---|---|---|
| Brno_HWR | 4,415 (3,445) | 55 MB |
| IAM | 13,353 (10,657) | 205 MB |
| READ, first 4,000 pages | 68,618 (54,156) | 1.1 GB |

## Results

| Dataset | Workers | Warm cache, lines/s | Cold cache, lines/s | First batch (warm / cold) | Padding |
|---|---|---|---|---|---|
| Brno_HWR | 0 | 2,600–3,800 | – | 0.02–0.04 s | 1.2% |
| Brno_HWR | 4 | 5,200–5,400 | – | 0.08 s | 1.2% |
| Brno_HWR | 8 | 6,550–6,750 | – | 0.14 s | 1.2% |
| IAM | 0 | 2,900–3,200 | 1,300 | 0.03 / 0.05 s | 1.4% |
| IAM | 4 | 4,150 | 2,900–3,000 | 0.09–0.11 / 0.12 s | 1.4% |
| IAM | 8 | 5,100–5,200 | 4,300 | 0.15–0.16 / 0.17 s | 1.4% |
| READ | 0 | 2,850–2,950 | 1,150 | 0.03 / 0.05 s | 2.8% |
| READ | 4 | 3,450–3,500 | 2,450–2,500 | 0.10 / 0.12 s | 2.8% |
| READ | 8 | 4,600–4,750 | 3,750 | 0.15–0.17 / 0.17–0.18 s | 2.8% |

Memory while loading (one run, warm cache). The PyTorch import alone takes about 530 MB of the main process
(290 MB anonymous).

| Dataset | Workers | Main process: USS / anonymous | Largest worker: PSS / USS |
|---|---|---|---|
| IAM | 0 | 791 / 386 MB | – |
| IAM | 8 | 237 / 292 MB | 225 / 171 MB |
| READ | 0 | 842 / 382 MB | – |
| READ | 4 | 277 / 292 MB | 419 / 338 MB |
| READ | 8 | 278 / 293 MB | 230 / 180 MB |

Synthetic 10M-line index: 1.5–1.65 s to the first batch IDs, about 19,000 batch IDs/s (1.1M sample IDs/s), 1.0 s to skip 10,000
batches on resume, and about 380 MB RSS on top of PyTorch (260 MB anonymous, the rest mapped index columns).

## Conclusion

- Throughput scales with workers up to the 6 physical cores. A cold SATA SSD costs about 60% of throughput
  without workers, 30% with 4 and 15–20% with 8.
- Without workers, the main process allocates about 95 MB while loading, the same for IAM and READ.
- Worker memory (170–420 MB PSS) does not grow with dataset size. PSS is the figure to read: RSS and
  anonymous memory count pages shared with the main process, and USS counts reclaimable shard pages.
- READ loads more slowly than IAM because its lines are wider (95th percentile 1,105 against 875 px).
- **Not measured:** 10M+ real lines in many shards, much larger than RAM. This is left to real training runs
  ([#24](https://github.com/michal-hradis/pero_training/pull/24)).
