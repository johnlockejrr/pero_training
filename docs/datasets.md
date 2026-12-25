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
- the line, page, region and document IDs, the page number, the reading order, the source and the split;
- the crop geometry and the margins around the plain crop (see
  [data preparation](data-preparation.md#line-geometry-and-crops));
- the optional alignment (spans, status, source and provenance).

Records are read one at a time when a batch is loaded. Nothing is decoded at startup.

**Index.** The columns are listed in `pero_training/data/index.py`:

- shard and record key;
- width and height of the plain crop, and the stored margins (rows above and below, columns at both ends);
- text length, raw and after NFC normalization (NFC can lengthen a text: U+0344 becomes two code points);
- source and split (IDs into the small `sources`/`splits` tables of `dataset.json`);
- 64-bit hashes of the document and page IDs, and of the (page, region) pair;
- page number within the document and reading order within the page;
- flags for geometry and alignment (attempted / has spans / covers the whole text);
- the alignment source;
- the line-ID hash.

There are no strings, so a sampler over 10M lines holds a few numeric arrays.

Lines of a page are stored consecutively in reading order. `runs(index["page"])` gives the contiguous
lines of each page, and `runs(index["region"])` those of each text region, for serialized multi-line
windows (#10). Pages of a document are ordered by `page_number` (they need not be stored consecutively),
so windows can also continue across pages. `select_samples(..., require=IndexFlags.ALIGNED_SPANS)`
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

**Immutability.** A finished dataset is never modified. Offline alignments go into a separate
alignment set that is read together with the dataset (`LineDataset(path, alignments=...)`, see
[alignment](alignment.md#alignment-sets)); other enriched data goes into a new dataset version.

**Content fingerprint.** `dataset.json` carries `content_fingerprint`: the sum (modulo 2^256) of the
SHA-256 digests of all stored record values (metadata and encoded image). It identifies the records, not
their order, the shard layout or the location, so a moved or copied dataset keeps it, and a rebuild with
any changed text or image gets another one, even if every other entry of `dataset.json` is equal. Each
unit entry stores the digest of its records when it is committed, and the writer combines them at
closing, so nothing is rehashed when a dataset is opened. Training records the fingerprints and refuses
to resume on changed data ([training](training.md)). Datasets finished before fingerprints existed have
none; training refuses them until `pero-training data fingerprint DATASET...` has read their records once
and added it to `dataset.json` (the only change ever made to a finished dataset). On a dataset that has a
fingerprint, the same command verifies it.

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

**Format versions.** `dataset.json` records the dataset format version and the record format version
(currently 2 and 2; version 2 added crop margins). A dataset of any other version is refused when it is
opened, and an interrupted preparation of another version is refused on resume, before anything is
processed. There is no migration: prepare the dataset again.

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
sample IDs in pools of `pool_size`. It sorts each pool by model-input width, then target length, and cuts it
greedily into batches within `BatchLimits`:

| Limit | Meaning |
|---|---|
| `max_samples` | samples per batch |
| `max_pixels` | padded input pixels: `samples × max input width × line_height` |
| `max_visual_tokens` | padded visual tokens: `samples × ceil(max input width / visual_stride)` |
| `max_target_length` | padded targets: `samples × max target length` |

The input width is `ceil(width × line_height / height)`, the width of a crop scaled to the model height.

The target length of a sample is the number of character tokens its text produces after the
`normalization` of the limits (`nfc`, the default, or `identity`; the `nfc_length` or `text_length`
column), plus `target_overhead` special tokens per sample. Use 0 for CTC, and the number of tokens the
decoder targets add for autoregressive models (e.g. 1 for EOS).
With `shuffle`, the batches of each pool are emitted in random order. Evaluation uses `shuffle=False`.

**Oversized samples.** Batching never truncates targets or trims images. A sample that does not fit the
limits on its own raises an error. Select the samples that fit with
`samples[limits.fits_alone(index, samples)]` and report how many were dropped. Serialized windows that
crop inside lines need reliable alignments and are built by #10 on top of this API.

**Loading.** `line_loader(dataset, batch_sampler, LineCollator(line_height), workers)` returns a
DataLoader. The batch sampler runs in each rank's main process. Workers only read and collate the samples
of the batches they receive, so the batches do not depend on the number of workers. `LineCollator`
resizes each plain crop to the line height, keeping its aspect ratio. It pads on the right with zeros and
returns a `LineBatch` of `uint8` images, with whole-line placements, true context widths and raw texts.
`line_loader(..., pin_memory=True)` pins the batches; `pero_training.augment.model_input(batch, device)`
copies them to the device and converts them to float in [0, 1] there (a quarter of the bytes of float
images cross the bus). A placement uses the actual horizontal scale `resized width / crop width`, so the
crop maps exactly onto its resized columns even though the width is rounded to whole columns.

For training, `LineCollator(..., augment=RecordAugmenter(...), seed=...)` augments records before
resizing, and `BatchLimits(width_factor=...)` reserves room for lines that augmentation widens; see
[augmentation](augmentation.md).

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
- documents, pages and regions;
- distributions of width, height, input width and text length;
- geometry and alignment coverage.

`--validate` also:

- checks that the index references every stored record exactly once, and reports rows that share a
  record, records no row references (missing samples) and rows that reference absent records;
- reads every record in storage order, decodes it, checks it against the data contracts and compares it
  with its index row.

It exits with code 1 if it finds problems.

## Benchmarks

`pero-training data benchmark` measures:

- the time to open a dataset, select samples and get the first batch;
- batch loading throughput;
- padding;
- memory of the main process and of the workers (Linux).

Memory figures are RSS, PSS (shared pages split between the processes that use them), USS (private
memory) and anonymous memory (what the process allocated: heap, arrays, tensors). RSS, PSS and USS also
count mapped shard and index pages, which are reclaimable page cache. `--cold` evicts the dataset's files
from the page cache first (`posix_fadvise`, no privileges needed). `benchmarks/synthetic_index.py`
measures selection, sampling and batching on a large synthetic index with no records.

All figures: Ryzen 5 2600X (6 cores, 12 threads), dataset on a local SATA SSD, batches of 32 training
lines, 48 px JPEG crops, one shard per dataset, two runs per row unless noted.

**Records** (`data benchmark`):

| Dataset | Lines (train) | Size |
|---|---|---|
| Brno_HWR (handwriting) | 4,415 (3,445) | 55 MB |
| IAM (handwriting) | 13,353 (10,657) | 205 MB |
| READ, first 4,000 pages (handwriting) | 68,618 (54,156) | 1.1 GB |

| Dataset | Workers | Warm cache, lines/s | Cold cache, lines/s | First batch (warm / cold) | Padding |
|---|---|---|---|---|---|
| Brno_HWR | 0 | 2,600–3,800 | – | 0.02–0.04 s | 1.2 % |
| Brno_HWR | 4 | 5,200–5,400 | – | 0.08 s | 1.2 % |
| Brno_HWR | 8 | 6,550–6,750 | – | 0.14 s | 1.2 % |
| IAM | 0 | 2,900–3,200 | 1,300 | 0.03 / 0.05 s | 1.4 % |
| IAM | 4 | 4,150 | 2,900–3,000 | 0.09–0.11 / 0.12 s | 1.4 % |
| IAM | 8 | 5,100–5,200 | 4,300 | 0.15–0.16 / 0.17 s | 1.4 % |
| READ | 0 | 2,850–2,950 | 1,150 | 0.03 / 0.05 s | 2.8 % |
| READ | 4 | 3,450–3,500 | 2,450–2,500 | 0.10 / 0.12 s | 2.8 % |
| READ | 8 | 4,600–4,750 | 3,750 | 0.15–0.17 / 0.17–0.18 s | 2.8 % |

Memory (one run, warm cache). About 530 MB of the main process (290 MB anonymous) is the PyTorch import,
before the dataset is opened:

| Dataset | Workers | Main process while loading: USS / anonymous | Largest worker: PSS / USS |
|---|---|---|---|
| IAM | 0 | 791 / 386 MB | – |
| IAM | 8 | 237 / 292 MB | 225 / 171 MB |
| READ | 0 | 842 / 382 MB | – |
| READ | 4 | 277 / 292 MB | 419 / 338 MB |
| READ | 8 | 278 / 293 MB | 230 / 180 MB |

Observations:

- Without workers, the main process allocates about 95 MB while loading, the same for both datasets. The
  rest of its USS growth is mapped shard pages (reclaimable), which grows with the share of the dataset
  read.
- Workers are forked from the main process, so their RSS and anonymous memory count pages shared with
  it. PSS is the meaningful per-worker figure: 170–420 MB, and it does not grow with dataset size.
- Throughput scales with workers up to the 6 physical cores. Cold reads from the SATA SSD cost about
  60 % of throughput without workers, 30 % with 4 and 15–20 % with 8, as workers overlap reads.
- READ lines are wider (95th percentile 1,105 px against 875 px for IAM), so it loads fewer lines per
  second.

**Index** (`benchmarks/synthetic_index.py --lines 10000000`). The test selected 10M samples, applied
source weights, filtered samples that do not fit alone, and used pools of 4,096.

- Time to the first batch IDs: 1.5–1.65 s (two runs).
- Throughput: about 19,000 batch IDs/s (1.1M sample IDs/s).
- Skipping 10,000 batches on resume: 1.0 s.
- Memory: about 380 MB RSS on top of the PyTorch import, of which about 260 MB is anonymous: four int64
  arrays (the selection, the group members, the pass permutation and a temporary). The rest is
  memory-mapped index columns, shared through the page cache.

**Not measured:** a full-size dataset (10M+ real lines, many shards, much larger than RAM). The
representative datasets above and the synthetic 10M index cover the format, the sampler and batching;
full-scale behaviour is checked in real training runs, with `pero-training data benchmark` (with and
without `--cold`) on the training machine. Datasets are expected on local storage; shared network storage
is not a supported target.

## Limitations

- The writer must be the only writer of its dataset.
- Duplicate line IDs across units are detected only when the writer is closed.
- There is no per-record sampling weight, only weights per source (group). A weight column can be added
  to the index format.
- The index stores character-token lengths (raw and NFC). Limits for subword tokenizers will need a cached
  tokenized length (#6/#11).
- LMDB opens every shard of a dataset in each process that reads it. With the default 4 GiB shards,
  that is about 25 handles for a 100 GB dataset.
