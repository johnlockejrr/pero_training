# Export

A trained checkpoint can be exported in two forms:

- an **inference bundle**: the native format, with everything inference needs and nothing else;
- a **PERO OCR engine**: an `ocr_engine.json` plus a TorchScript network. The unmodified
  [PERO OCR](https://github.com/DCGM/pero-ocr) loads it like any other CTC line engine (tested with
  pero-ocr **0.8.0**, see [decision 0003](decisions/0003-pero-compatibility.md)).

```bash
pero-training model export runs/first/checkpoints/best.pt --output models/first             # bundle
pero-training model export runs/first/checkpoints/best.pt --format pero-ocr --output models/first-pero \
    [--python /path/to/pero-env/bin/python]
```

**TorchScript and PyTorch versions.** PERO OCR loads TorchScript, which PyTorch removed in 2.16
(`torch.jit.script`, `load` and `save` no longer exist). pero-ocr 0.8.0 itself requires `torch<2.14`.
The TorchScript file is therefore written by `--python`: the interpreter of another environment,
normally the pero-ocr one (setup under [Parity](#parity)), which only needs torch. The file is then
written by the torch that will load it. Without `--python` the file is written in-process, which works
only with torch < 2.16. Everything else (bundle, compatibility checks, `ocr_engine.json`) is done by
this project's environment.

Both outputs work everywhere a model is accepted for inference. `evaluate model` takes a checkpoint, a
bundle directory or an `ocr_engine.json` (see below).

## Inference bundle

A bundle is a directory:

| File | Content |
| --- | --- |
| `bundle.json` | `format` (`pero_training.bundle`), `format_version` (1), `model_type`, the inference config sections (`model`, `preprocessing`, `text`, `crop`), the tokenizer (vocabulary, layout, normalization, unknown policy), the weights file with its SHA-256, and `info` (provenance: source checkpoint and step) |
| `model.safetensors` | the weights ([safetensors](https://github.com/huggingface/safetensors): no pickled code) |

Preprocessing belongs to the model. Line height and channel order (`preprocessing`), the crop geometry
(`crop`: how lines are cut from pages, e.g. the vertical scale) and text normalization are therefore
stored in the bundle. The training config, optimizer state and data references are not.
`bundle.json` is written last, so a directory that has one is complete.
`load_bundle(directory)` (or `load_model(path)` for either form) checks the format version and the
checksum, then rebuilds the model.

The `crop` section has to describe the data the model was trained on. The trainer checks this: a run
fails if a dataset records other crop geometry than the run's `crop` section (height, mode, vertical
scale, baseline position, top padding, horizontal padding, smoothing). Margins do not count. Datasets
imported from line lists record no crop geometry and are not checked.

## PERO OCR engine

`--format pero-ocr` writes:

| File | Content |
| --- | --- |
| `ocr_engine.json` | `checkpoint` (`model.pt`, relative), `line_px_height` (`preprocessing.line_height`), `line_vertical_scale` (`crop.vertical_scale`), `net_name`, the ordered `characters`, `exported: true` |
| `model.pt`, `model.pt.cpu` | the TorchScript network (`pero_training/models/pero_network.py`). PERO loads `model.pt` on GPUs and `model.pt.cpu` on the CPU. |
| `bundle.json`, `model.safetensors` | the inference bundle of the same model |

The engine pads every batch with zeros. Lines start 32 px from the left. The width is the widest line
of the batch rounded up to a multiple of 32, plus 32 px on each side. The engine converts this input to
float in [0, 1] (BGR) and calls `model(x)` with `x` of shape `[N, 3, H, W]`. The network returns logits
`[N, characters + 1, W / 4]` with the blank last. The engine decodes them greedily over all frames,
padding included.

**GPU file.** When the writing interpreter has a GPU, `model.pt` is scripted on it. The recurrent
weights are then flattened into cuDNN's buffer layout, and the file keeps that layout. Without it,
cuDNN repacks the weights on every call (PyTorch warns *"RNN module weights are not part of single
contiguous chunk of memory"*). PERO's own models are stored the same way. The layout is cuDNN's and may
change between versions, so it is produced by the GPU, not imitated. Without a GPU, `model.pt` is a copy
of the CPU file; `model export` warns, and `ocr_engine.json` records `checkpoint_scripted_on: cpu`. On an
RTX 4090 with the model below, PERO ran 390 lines/s with the CPU-written file and 450 lines/s with the
GPU-written one (453 lines/s for PERO's universal model).

The exported network is rebuilt from the bundle by `pero_training/models/pero_network.py`. That module
imports only torch and the standard library (it also reads safetensors itself), so the pero-ocr
environment can run it as a script. It processes the full input width without masking, which is exactly
what the native model computes for a single line that fills its batch (see [models](models.md)).

Only models that PERO can run as trained are exported. Anything else is refused with the reasons
(`pero_compatibility(config)`):

- horizontal stride 4 (PERO assumes 4 columns per frame);
- encoder frame counts that are a multiple of `2^(scales − 1)` for every engine input (at most 4
  encoder scales);
- BGR channel order;
- `crop.mode: line_height`, no horizontal padding and no smoothing (the geometry of PERO's cropper);
- `crop.height` equal to `preprocessing.line_height` (PERO crops lines at the model height).

The Transformer interface (`encode` / `adapt` / `decode_step`) is exported together with the
Transformer model (#11).

### Parity

What we check:

- **Network**: the network rebuilt from the bundle equals the native model on engine inputs (CPU and
  CUDA), and the TorchScript file equals that network (with torch < 2.16); `tests/test_export.py`.
- **Unmodified engine**: `tests/test_export.py::test_freshly_trained_model_runs_in_unmodified_pero_ocr`
  trains a small model with the trainer and exports it. It then runs the export in a separate
  pero-ocr 0.8.0 environment through `tests/pero_engine/run_engine.py`, which imports only `pero_ocr`.
  With one line per call, the engine's logits and transcripts must equal ours. With the engine's own
  batching, its transcripts are scored by the shared evaluator. The test runs on the CPU, and also on
  the GPU when both environments have CUDA (there it also checks that the engine prints no repacking
  warning). The runner disables TF32 for this comparison (`--no-tf32`, see below). The test runs when `PERO_OCR_PYTHON`
  points to the Python of a pero-ocr install, and the CI job `pero-ocr` provides one:

  ```bash
  uv venv --python 3.12 /path/to/pero-env
  VIRTUAL_ENV=/path/to/pero-env uv pip install "pero-ocr==0.8.0" "torch==2.13.*" torchvision \
      --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu
  PERO_OCR_PYTHON=/path/to/pero-env/bin/python uv run pytest tests/test_export.py
  ```

  (pero-ocr 0.8.0 requires `torch<2.14`, so it cannot share this project's environment. The test
  writes the TorchScript file with that interpreter, as `--python` does.)

Measured with a CTC model fine-tuned from the universal PERO model on a 705-line handwritten
validation set (BF16 training):

| Inference | CER | Compared with PERO on the CPU |
| --- | --- | --- |
| PERO OCR 0.8.0 on the CPU, the engine's own batching | 3.80% | — |
| PERO OCR 0.8.0 on the GPU (RTX 4090), the engine's own batching | 3.81% | 1 line differs |
| `evaluate model ocr_engine.json` (our batches, engine layout) | 3.80% | 7 lines differ |
| `evaluate model` on the bundle (native, masked batches) | 3.95% | 149 lines differ |

With one line per call, PERO's logits equal those of our network to at most 1.0·10⁻³ on all 705 lines
(CPU, and GPU without TF32).

The native model sees each line with zero padding only to the right. The engine adds 32 px of zeros on
the left as well, and pads every line to the batch width, then decodes the padding frames too. Those
are inputs the model saw neither in training nor in validation, and transcripts differ accordingly
(here the engine is slightly better). Within the engine, batching changes a few transcripts because
the batch width changes the right padding. The remaining logit differences between the engine and our
recognizer come from the PyTorch versions (2.13 vs 2.14) and thread counts.

**TF32 on GPUs.** cuDNN computes float32 convolutions in TF32 by default on Ampere and newer GPUs. PERO
does not change that, so on such GPUs its logits differ from exact float32 by up to about 0.5 for this
model, the same as our own network's GPU logits do. Transcripts are hardly affected (1 of 705 lines
above). Without TF32, GPU and CPU agree to 10⁻³.

## Evaluating exported engines

```bash
pero-training evaluate model models/first-pero/ocr_engine.json DATASET --split test --output eval/
```

With a torch that still loads TorchScript (< 2.16), this runs any exported PERO CTC engine with the engine's input layout and greedy decoding, and scores
it with the shared evaluator. Legacy engines are covered too, e.g. the universal models: the engine
takes `line_px_height` from `ocr_engine.json`, and text normalization and evaluation options from
`-c/-o`. Each of our batches is one engine call. The engine batches lines by width itself, so results
can differ slightly from a real PERO run, as in the table above. For the engine's own results, run
PERO OCR and score its transcripts with `evaluate predictions` ([evaluation](evaluation.md)).
