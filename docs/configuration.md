# Configuration

Runs are configured with YAML files validated against typed models (`pero_training.config.Config`).
`configs/base.yaml` is the default config with comments; field descriptions in `config.py` cover the keys whose
meaning is not clear from the name. `configs/models/` holds reference models.

- **Unknown keys are errors** that name the file and the dotted key.
- **Overrides:** `-o dotted.key=value`, with the value parsed as YAML (`-o run.output_dir=null`).
- **Resolved config:** `pero-training config check FILE` prints the config with all defaults and overrides
  applied. Runs, checkpoints and bundles store this form, so later changes of defaults do not change them.

| Section | Purpose |
|---|---|
| `run` | name, global seed, output directory |
| `preprocessing` | conversion of stored crops to model input (below) |
| `text` | normalization and symbols outside the vocabulary: [text](design/text.md) |
| `crop` | line cropping from page images: [data preparation](data-preparation.md#line-crops) |
| `augmentation` | training-time [augmentation](augmentation.md) |
| `evaluation` | relaxed scores and number of examples: [evaluation](evaluation.md) |
| `model` | model family, backbone, encoder, decoder: [models](models.md) |
| `data` | dataset mixture, batch limits, validation subset, loading: [training](training.md#dataset-mixtures) |
| `training` | steps, optimizer, schedule, precision, devices, intervals, ClearML: [training](training.md) |

**Preprocessing belongs to the model:** training, evaluation and export must use the same values.
`line_height` is the height of model input in pixels (PERO models use 48). `channel_order` is the order fed to
the network (`bgr` as in PERO, or `rgb`); stored crops are always BGR.

**Versioning.** `format_version` (now `1`) is bumped when a change makes existing files invalid or changes the
meaning of a key, not when an optional key is added. Other versions are refused. Datasets, checkpoints and
bundles carry their own versions.
