# Datasets, sampling and batching

Training data is stored as **sharded LMDB** datasets ([decision 0001](decisions/0001-sharded-lmdb.md)).
They are written by the preparation commands ([data preparation](data-preparation.md)), converted from
directory datasets, or imported from legacy PERO image LMDBs.

```bash
pero-training prepare page-xml pages/ --images images/ --output datasets/brno   # LMDB is the default format
pero-training data convert datasets/brno_dir --output datasets/brno              # directory → LMDB
pero-training prepare lines train.txt --images-lmdb legacy.lmdb --output datasets/legacy
pero-training data stats datasets/brno --validate
pero-training data benchmark datasets/brno --workers 8 --max-pixels 1500000 --split train
```

## Format

```
dataset.json            format and version, number of samples, shards, string tables, settings, totals
settings.json           preparation settings (checked when an interrupted preparation resumes)
index/<column>.npy      numeric index, one row per sample, memory-mapped
shards/00000.lmdb ...   records (single-file LMDB environments)
```

**Sample IDs.** Sample `i` is row `i` of the index. IDs are stable for a dataset version, since finished
datasets are immutable. The line ID (a string) is stable across re-preparation. `LineDataset.find(line_id)`
looks it up through the index's line-ID hashes.

**Records.** Each record holds the JSON metadata of `pero_training.data.records`, followed by the encoded
image (JPEG or PNG, as prepared). The metadata contains:

- the raw transcription;
- the line, page and document IDs, the reading order, the source and the split;
- the crop geometry;
- the optional alignment (spans, status, source and provenance).

Records are read one at a time when a batch is loaded. Nothing is decoded at startup.

**Index.** The columns are listed in `pero_training/data/index.py`:

- shard and record key;
- width and height;
- raw text length;
- source and split (IDs into the small `sources`/`splits` tables of `dataset.json`);
- 64-bit hashes of the document and page IDs;
- reading order;
- flags for geometry and alignment (attempted / has spans / covers the whole text);
- the alignment source;
- the line-ID hash.

There are no strings, so a sampler over 10M lines holds a few numeric arrays.

Lines of a page are stored consecutively in reading order. `runs(index["page"])` gives the contiguous
lines of each page for serialized multi-line windows (#10). `select_samples(..., require=IndexFlags.ALIGNED_SPANS)`
selects the lines with usable alignments.

**Writing and restart.** Each unit (a page, or a chunk of a line list) is written in one LMDB transaction:

- the unit's records;
- its index rows;
- an entry naming the unit and its statistics.

A unit is therefore either committed or absent. `--resume` continues after the last committed unit, and
no repair is needed. A new shard starts when the current one exceeds `--shard-mb` (default 4096 MiB). A
unit is never split between shards.

When the writer closes, it:

1. concatenates the stored index rows into `index/`;
2. checks line-ID uniqueness;
3. writes `dataset.json`.

The uniqueness check sorts the line-ID hashes, so no set of IDs is held in memory. It then compares the
actual IDs of any equal hashes. A duplicate is reported and leaves the dataset unfinished. Directory
datasets detect duplicates earlier, while writing.

**Immutability.** A finished dataset is never modified. Enriched data, such as offline alignments (#19),
goes into a new dataset version.

**Legacy PERO data.** Legacy datasets are image-only LMDBs whose keys are the image names from a line
list, plus that line list (`<image name> <transcription>`). Import them with
`prepare lines --images-lmdb`. Line IDs are the image names without their extension, as for line lists
read from files.

## Reading

`LineDataset(path)`:

- `len(dataset)`;
- `dataset[i]` returns a `LineRecord`;
- `dataset.raw(i)` returns the metadata and the image bytes without decoding;
- `dataset.metadata(i)`;
- `dataset.index[column]`.

Opening reads only `dataset.json`. Index columns are memory-mapped when first used, and the page cache
shares them between processes. Shards open lazily, read-only and without locks, once per process. A
dataset object can be pickled into DataLoader workers, and handles inherited through `fork` are never
reused.

## Sampling

Samplers work on sample IDs and the index (`pero_training/data/sampling.py`). Their output is a pure
function of the seed, the rank and the world size.

- `select_samples(index, sources, splits, splits=[...], sources=[...], require=flags, mask=...)` returns
  the sorted IDs of the selected samples.
- `TrainingSampler(samples, seed, rank, world_size, groups, weights, replacement, block_size)` gives an
  endless stream of IDs for one rank.
  - **Groups.** By default all samples form one group. `source_weights(...)` makes one group per source,
    with the given weights. A missing weight, or a weight for a source with no selected samples, is an
    error. At each draw, a group is chosen by weight with the rank's random generator.
  - **Without replacement** (the default), each group goes through passes. A pass is a permutation that
    is the same on all ranks, and rank `r` takes every `world_size`-th element starting at `r`. Within a
    pass, ranks therefore see disjoint samples.
  - **With replacement**, samples are drawn uniformly per rank.
  - **`block_size > 1`** keeps blocks of consecutive samples together (shuffled inside). This improves
    read locality on slow or shared storage. The default is fully random order, which suits local NVMe or
    a page-cached dataset.
- `evaluation_samples(samples, rank, world_size)` gives a contiguous part of the selection to each rank.
  Every sample is evaluated exactly once: there is no padding and nothing is counted twice under DDP.
  Ranks may differ by one sample, and so they may produce different numbers of batches. Evaluation must
  therefore sum metrics over ranks at the end, not run a collective operation per batch.

## Batching

`DynamicBatchSampler(index, samples, limits, pool_size, shuffle, seed, rank, start)` takes a stream of
sample IDs in pools of `pool_size`. It sorts each pool by model-input width, then text length, and cuts it
greedily into batches within `BatchLimits`:

| Limit | Meaning |
|---|---|
| `max_samples` | samples per batch |
| `max_pixels` | padded input pixels: `samples × max input width × line_height` |
| `max_visual_tokens` | padded visual tokens: `samples × ceil(max input width / visual_stride)` |
| `max_text_length` | padded text: `samples × max raw text length` (code points; an upper bound for character tokenizers) |

The input width is `ceil(width × line_height / height)`, the width of a crop scaled to the model height.
With `shuffle`, the batches of each pool are emitted in random order. Evaluation uses `shuffle=False`.

**Oversized samples.** Batching never truncates targets or trims images. A sample that does not fit the
limits on its own raises an error. Select the samples that fit with
`samples[limits.fits_alone(index, samples)]` and report how many were dropped. Serialized windows that
crop inside lines need reliable alignments and are built by #10 on top of this API.

**Loading.** `line_loader(dataset, batch_sampler, LineCollator(line_height), workers)` returns a
DataLoader. The batch sampler runs in each rank's main process. Workers only read and collate the samples
of the batches they receive, so the batches do not depend on the number of workers. `LineCollator`
resizes each crop to the line height, keeping its aspect ratio. It pads on the right with zeros, scales to
[0, 1] and returns a `LineBatch`, with whole-line placements, true context widths and raw texts.
Configurable preprocessing and augmentation are #18.

**Checkpoints and restart.** The batch stream of a rank is determined by the seed, the rank, the world
size, the selection and the limits. A training run records the number of batches it has consumed (not
how far the sampler got: the DataLoader prefetches). To resume, it creates the sampler with
`start=consumed`. Skipping uses only the index, about 1 s per 10,000 batches. Continuation is
deterministic for the same world size and the same settings. A different world size gives a different but
valid stream.

**Small and sharded datasets** with the same records give identical batches for the same seed: sample IDs
and order do not depend on sharding (tested).

## Statistics and validation

`pero-training data stats DATASET` prints the following, computed from the index only:

- counts per source and split;
- documents and pages;
- distributions of width, height, input width and text length;
- geometry and alignment coverage.

`--validate` also reads every record in storage order. It decodes the record, checks it against the data
contracts and compares it with its index row. It exits with code 1 if it finds problems.

## Benchmarks

`pero-training data benchmark` measures:

- the time to open a dataset, select samples and get the first batch;
- batch loading throughput;
- padding;
- memory of the main process and of the workers (Linux).

Memory figures are RSS, PSS (shared pages split between the processes that use them) and USS (private
memory). `benchmarks/synthetic_index.py` measures selection, sampling and batching on a large synthetic
index with no records.

The figures below come from a Ryzen 5 2600X (6 cores) with the dataset on a SATA SSD, with a warm page
cache.

**Records** (`data benchmark`). The dataset is OCR_Brno_HWR: 4,415 lines, 48 px JPEG crops, 55 MB, one
shard. 3,445 training lines were used, with batches of 32 lines.

| Workers | Lines/s (2 runs) | First batch | Padding | Main process USS | Max worker PSS / USS |
|---|---|---|---|---|---|
| 0 | 2,600–3,800 | 0.02–0.04 s | 1.2 % | 634 MB (527 MB before opening) | – |
| 4 | 5,200–5,400 | 0.08 s | 1.2 % | 236 MB | 244 / 180 MB |
| 8 | 6,550–6,750 | 0.14 s | 1.2 % | 237 MB | 154 / 115 MB |

About 530 MB of the main process is the PyTorch import. Workers are forked from it, so their RSS counts
shared pages; PSS and USS are the meaningful figures.

**Index** (`benchmarks/synthetic_index.py --lines 10000000`). The test selected 10M samples, applied
source weights, filtered samples that do not fit alone, and used pools of 4,096.

- Time to the first batch IDs: 1.65 s.
- Throughput: about 19,000 batch IDs/s (1.1M sample IDs/s).
- Skipping 10,000 batches on resume: 1.0 s.
- Memory: about 380 MB on top of the PyTorch import. Of this, about 120 MB is memory-mapped index columns
  shared through the page cache. The rest is four int64 arrays: the selection, the group members, the
  pass permutation, and a temporary.

**Not measured yet:**

- a representative 10k–100k-line subset;
- the full 10M+ line dataset with real records;
- a cold page cache;
- local NVMe compared with shared storage or a local shard cache.

These need maintainer data and hardware; run `pero-training data benchmark` there and add the results
here.

## Limitations

- The writer must be the only writer of its dataset.
- Duplicate line IDs across units are detected only when the writer is closed.
- There is no per-record sampling weight, only weights per source (group). A weight column can be added
  to the index format.
- Text length in the index is the raw code-point length. Limits for subword tokenizers will need a cached
  tokenized length (#6/#11).
- LMDB opens every shard of a dataset in each process that reads it. With the default 4 GiB shards,
  that is about 25 handles for a 100 GB dataset.
