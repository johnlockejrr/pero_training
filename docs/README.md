# Documentation

## Guides

In the order of a typical project:

1. [Data preparation](data-preparation.md): PAGE XML or line images → dataset
2. [Datasets](datasets.md): storage, sampling, batching
3. [Alignment](alignment.md): character positions from a CTC model, screening of transcriptions
4. [Multi-line windows](windows.md): samples of several lines (optional, not used by the trainer)
5. [Augmentation](augmentation.md)
6. [Models](models.md): CTC and encoder–decoder
7. [Training](training.md): mixtures, checkpoints, resume, DDP
8. [Evaluation](evaluation.md): CER/WER, comparing runs
9. [Export](export.md): bundles and PERO OCR engines

[Configuration](configuration.md) applies to all of them.

## Reference

- [Data contracts](design/contracts.md): coordinate frames, line records, alignments, batches
- [Text](design/text.md): normalization, vocabularies, tokenization

## Decisions

- [0001 Sharded LMDB storage](decisions/0001-sharded-lmdb.md)
- [0002 Lightning Fabric orchestration](decisions/0002-lightning-fabric.md)
- [0003 PERO OCR compatibility target](decisions/0003-pero-compatibility.md)
- [0004 Code reuse and provenance](decisions/0004-code-reuse.md)

## Records

- [Experiments](experiments/README.md): dated reports of every experiment and benchmark
- [History](history/README.md): dated audits and other notes that are no longer maintained

## Working on the repository

- [Contributing](CONTRIBUTING.md): workflow, setup, checks, rules
