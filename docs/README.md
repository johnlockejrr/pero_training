# Documentation

- [Contributing](CONTRIBUTING.md): development setup, checks, and the rules every change follows.
- [Configuration](configuration.md): config files, versioning, overrides and resolved configs.
- [Data preparation](data-preparation.md): cropping lines from PAGE XML pages, importing line lists,
  splits, problem reports, restart and the directory dataset format.
- [Datasets, sampling and batching](datasets.md): the sharded LMDB format and its index, samplers for
  training and evaluation under DDP, dynamic batching, statistics, validation and benchmarks.
- [Offline alignment](alignment.md): forced alignment of transcriptions to line crops with a CTC model
  (`data align`), quality checks, alignment sets stored next to datasets, previews and measured accuracy.
- [Augmentation](augmentation.md): training-time geometric (CPU) and pixel (device) augmentation,
  presets, seeding and the `data augment-preview` collage.
- [Evaluation](evaluation.md): CER/WER definitions, the evaluator, result files, prediction files,
  comparing runs, throughput and DDP.
- [Models](models.md): the CTC baseline (VGG backbone, multiscale recurrent encoder), the Transformer
  encoder, the autoregressive encoder–decoder, losses, decoding, checkpoints and the import of PERO
  `VGG_LSTM_B64_L17_S4_CB4` weights.
- [Training](training.md): the step loop, dataset mixtures, loss normalization across microbatches and
  ranks, validation, checkpoints, resume and warm start, DDP, reporting (ClearML) and measured throughput.
- [Export](export.md): inference bundles, the PERO OCR engine export, its compatibility checks and the
  parity tests against the unmodified engine.
- [Data contracts](design/contracts.md): line records, alignments, batches, visual sequences, coordinate
  frames and text offsets shared by all components.
- [Text](design/text.md): normalization with offset maps, vocabularies, tokenization and special tokens.
- Decisions (why things are the way they are):
  - [0001 Sharded LMDB storage](decisions/0001-sharded-lmdb.md)
  - [0002 Lightning Fabric orchestration](decisions/0002-lightning-fabric.md)
  - [0003 PERO OCR compatibility target](decisions/0003-pero-compatibility.md)
  - [0004 Code reuse and provenance](decisions/0004-code-reuse.md)

Documentation describes what exists. A change updates the document that describes the behaviour it
changes; plans live in GitHub issues, not here.
