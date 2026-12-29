# 0001 Sharded LMDB storage

**Status:** accepted (2026-12-24). Implemented by #2; the format is described in [datasets](../datasets.md).

## Context

Training sets reach 10M+ lines. The previous PERO training code kept all transcriptions and file names in
process memory and loaded images from one LMDB, which costs memory per worker and slows startup.

## Decision

Datasets are stored as **sharded, immutable LMDB** files with a compact memory-mapped numeric index:

- shards hold the compressed image, raw transcription, optional alignment and geometry per record,
  read lazily per worker;
- the index holds only numbers (shard and record IDs, width, height, text length, source, split, weight,
  document grouping, reading order, alignment flags), so samplers select lines without loading strings;
- alignments added later go into a new immutable dataset version or a keyed sidecar; active shards are
  never modified.

No other storage backend is required. Simple directory datasets exist only as an import and fixture format.

## Consequences

One storage implementation to optimize and benchmark. Shards can be copied to local disks of training
nodes. Changing record content means writing a new dataset version.
