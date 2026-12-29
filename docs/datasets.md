# Datasets, sampling and batching

Training data is stored as immutable, sharded LMDB ([decision 0001](decisions/0001-sharded-lmdb.md)), written by
[data preparation](data-preparation.md).

```bash
pero-training data stats datasets/brno --validate
pero-training data benchmark datasets/brno --workers 8 --max-pixels 1500000 --split train
pero-training data convert datasets/brno_dir --output datasets/brno     # directory → LMDB
```

## Format

```
dataset.json            versions, number of samples, shards, sources and splits, settings, totals, fingerprint
settings.json           preparation settings (checked on resume)
index/<column>.npy      numeric index, one row per sample, memory-mapped
shards/00000.lmdb ...   records (single-file LMDB environments)
```

- **Sample ID:** the index row, stable for one dataset. The **line ID** is a string, stable across
  re-preparation; `LineDataset.find(line_id)` looks it up.
- **Record:** JSON metadata (`pero_training.data.records`) and the encoded image, read when a batch is loaded.
  See [line records](design/contracts.md#line-records) for the fields.
- **Index:** numbers only (`pero_training/data/index.py`), so a sampler over 10M lines holds a few arrays. It has
  widths and heights, text lengths (raw and NFC), source and split, hashes of the line, page, region and document
  IDs, page number, reading order, and alignment flags and source.
- **Order:** lines of a page are consecutive, in reading order. `runs(index["page"])` and
  `runs(index["region"])` give the lines of each page and region; order the pages of a document by `page_number`.
  [Windows](windows.md) combine consecutive lines.
- **Commits:** a page or list chunk is one transaction, either stored or absent, so `--resume` needs no repair. A
  new shard starts after `--shard-mb` (default 4096 MiB).
- **Versions:** other format versions are refused. There is no migration: prepare the dataset again.

**A finished dataset is never modified.** [Alignment sets](alignment.md#alignment-sets) are stored next to it;
other changes need a new dataset.

**Content fingerprint.** `dataset.json` identifies the stored records (text, metadata, images) independently of
their order, sharding and location. Training refuses to resume on changed records. Datasets from before
fingerprints existed need `pero-training data fingerprint DATASET` once, which adds it; on others the command
verifies it.

## Reading

`LineDataset(path)` opens only `dataset.json`; index columns and shards open when first used. `dataset[i]` returns
a `LineRecord`, `dataset.raw(i)` the metadata and undecoded image, and `dataset.index[column]` a column. The
object can be pickled into loader workers. Keep datasets on local storage; network storage is not a supported
target.

`data stats` summarizes the index. With `--validate` it also reads every record, compares it with its index row,
checks that each record is referenced exactly once, and exits with code 1 if it finds problems.

## Sampling

Samplers (`pero_training/data/sampling.py`) use only the index. Their output depends only on the seed, the rank
and the world size.

- `select_samples(index, sources, splits, ...)` selects by split, source, mask or flags; for example,
  `require=IndexFlags.ALIGNED_SPANS` gives lines with usable alignments.
- `TrainingSampler` is an endless stream for one rank.
  - By default each pass is a permutation shared by all ranks, which take disjoint parts of it.
    `replacement=True` draws uniformly instead.
  - `source_weights(...)` makes one group per source, drawn by weight. Weights must match the selected sources.
    There are no per-line weights.
  - `block_size > 1` keeps consecutive samples together, for slow storage.
- `evaluation_samples` gives each rank a contiguous part, each sample exactly once. Ranks may get different
  numbers of batches, so gather metrics at the end instead of calling a collective per batch.

## Batching

`DynamicBatchSampler` takes pools of `pool_size` samples, sorts each by input width and target length, and cuts it
into batches within `BatchLimits`. Training emits the batches of a pool in random order.

| Limit | Meaning |
|---|---|
| `max_samples` | samples per batch |
| `max_pixels` | `samples × max input width × line_height` |
| `max_visual_tokens` | `samples × ceil(max input width / visual_stride)` |
| `max_target_length` | `samples × max target length`: characters after `normalization`, plus `target_overhead` special tokens (0 for CTC, 1 for an end token) |

- **Oversized samples** are never truncated; one that exceeds the limits alone is an error. Select the others with
  `samples[limits.fits_alone(index, samples)]` and report how many were dropped.
- **Loading:** `line_loader(dataset, batch_sampler, LineCollator(line_height), workers)` resizes plain crops to the
  line height, pads on the right and returns `uint8` [`LineBatch`es](design/contracts.md#batches). Batches do not
  depend on the number of workers. `pero_training.augment.model_input` moves them to the device as floats.
- **Resume:** pass `start=<consumed batches>`. The stream continues exactly for the same settings and world size.

## Limitations

- LMDB opens every shard in each process: about 25 handles per 100 GB with default shards.
- Target limits count characters. Subword tokenizers will need a cached token length.
- Loading of 10M+ real lines has not been measured. See
  [measured throughput and memory](experiments/2026_12_24_data_loading_throughput.md) for smaller sets and a
  synthetic 10M-line index (`benchmarks/synthetic_index.py`), and run `data benchmark` (with `--cold` for an empty
  page cache) on the training machine.
