# Configuration

Runs are configured with YAML files validated against typed models (`pero_training.config.Config`,
built with pydantic).

- **Unknown keys are errors.** Error messages name the file and the dotted key, e.g.
  `preprocessing.line_hieght: unknown key (check spelling and section)`.
- **Defaults** are defined in code. `configs/base.yaml` lists every key of the current format with its
  default; the values of `augmentation.geometry` and `augmentation.pixel` are commented out there, so
  that an augmentation preset can fill them.
- **Overrides** use `dotted.key=value`; the value is parsed as YAML
  (`-o preprocessing.line_height=64`, `-o run.output_dir=null`).
- **Resolved config**: `pero-training config check FILE` prints the config with all defaults filled in and
  overrides applied. Runs and exported bundles store this resolved form, never the partial input file, so
  that later changes of defaults cannot change the meaning of a stored run.

## Versioning

`format_version` identifies the config file format (currently `1`). It is bumped when a change makes
existing files invalid or changes the meaning of a key; adding an optional key with a default that keeps
old behaviour does not bump it. Files with an unsupported version are rejected with an error.

Artifacts (datasets, checkpoints, inference bundles) carry their own format versions, defined with those
artifacts.

## Sections

| Section | Purpose |
|---|---|
| `run` | Run name, global seed, output directory. |
| `preprocessing` | Conversion of stored line crops to model input. It is part of the model: training, evaluation and exported inference must use the same values. |
| `text` | Normalization policy (`nfc`, `identity`) and handling of symbols outside the vocabulary (`error`, `replace` with `unknown_symbol`); see [text](design/text.md). |
| `crop` | Line cropping from page images during data preparation; see [data preparation](data-preparation.md). |
| `augmentation` | Training-time augmentation (`preset`, `geometry`, `pixel`); see [augmentation](augmentation.md). |
| `evaluation` | OCR evaluation (`relaxed` scores, number of `examples`); see [evaluation](evaluation.md). |
| `model` | Recognition model (`type`, `backbone`, `encoder`, `output_kernel` for CTC, `decoder` for encoder–decoders); see [models](models.md). Reference configurations are in `configs/models/`. |
| `data` | Training data: the dataset mixture (`datasets` with name, path, weight and splits), batch limits, validation subset and loading; see [training](training.md). |
| `training` | The training loop: steps, accumulation, optimizer, schedule, clipping, precision, devices, vocabulary, log/eval/checkpoint intervals, ClearML; see [training](training.md). |

Further sections (export) are added with the features that use them.

## Preprocessing contract

`preprocessing.line_height` is the height of model input lines in pixels (PERO models use 48).
`preprocessing.channel_order` is the channel order of network input (`bgr`, as PERO feeds its networks, or
`rgb`). Stored crops are always BGR (see [data contracts](design/contracts.md)).
