# Export

A trained checkpoint can be exported in two forms:

- an **inference bundle**: the native format, with everything inference needs and nothing else;
- a **PERO OCR engine**: an `ocr_engine.json` plus a TorchScript network. The unmodified
  [PERO OCR](https://github.com/DCGM/pero-ocr) loads it like any of its own line engines: CTC models as
  CTC engines, encoder–decoder models as Transformer engines (tested with pero-ocr **0.8.0**, see
  [decision 0003](decisions/0003-pero-compatibility.md)).

```bash
pero-training model export runs/first/checkpoints/best.pt --output models/first             # bundle
pero-training model export runs/first/checkpoints/best.pt --format pero-ocr --output models/first-pero \
    [--python /path/to/pero-env/bin/python]
```

The output directory must not exist, or must be empty. An export is built in a staging directory next to
it and moved into place only when it is complete. A failed export therefore leaves nothing behind, and
files of different exports never mix.

**TorchScript and PyTorch versions.** PERO OCR loads TorchScript, which PyTorch removed in 2.16
(`torch.jit.script`, `load` and `save` no longer exist). pero-ocr 0.8.0 itself requires `torch<2.14`.
The TorchScript file is therefore written by `--python`: the interpreter of another environment,
normally the pero-ocr one (setup under [Parity](#parity)), which only needs torch. The file is then
written by the torch that will load it. Without `--python` the file is written in-process, which works
only with torch < 2.16. Everything else (bundle, compatibility checks, `ocr_engine.json`) is done by
this project's environment.

`evaluate model` takes a checkpoint, a bundle directory or an `ocr_engine.json`; see
[Evaluation presets](#evaluation-presets).

## Inference bundle

A bundle is a directory:

| File | Content |
| --- | --- |
| `bundle.json` | `format` (`pero_training.bundle`), `format_version` (1), `model_type`, the inference config sections (`model`, `preprocessing`, `text`, `crop`), the tokenizer (vocabulary, layout, normalization, unknown policy), the weights file with its SHA-256, and `info` (provenance: source checkpoint and step) |
| `model.safetensors` | the weights ([safetensors](https://github.com/huggingface/safetensors): no pickled code) |

Preprocessing belongs to the model, so the bundle stores it:

- line height and channel order (`preprocessing`);
- the crop geometry and the cropper's identity (`crop`, e.g. `cropper: curved-arc@1`);
- text normalization.

The training config, optimizer state and data references are not stored. `load_bundle(directory)` (or
`load_model(path)` for either form) checks the format version and the checksum, then rebuilds the model.

The `crop` section has to describe the data the model was trained on, and the trainer checks this. A run
fails if a dataset records crop settings that differ from the run's `crop` section in any of: height,
mode, vertical scale, baseline position, top padding, horizontal padding, smoothing, cropper. Margins do
not count.

- **Recorded settings**: datasets prepared from pages record `crop` in their settings.
- **Converted datasets** (`data convert`) keep the source's settings under `source_settings`; the check
  follows them.
- **Older datasets**: those recorded before `crop.cropper` existed count as `curved-arc@1`, the only
  version so far.
- **Line-list imports** record no crop settings and are not checked.

## PERO OCR engine

`--format pero-ocr` writes:

| File | Content |
| --- | --- |
| `ocr_engine.json` | `checkpoint` (`model.pt`, relative), `line_px_height` (`preprocessing.line_height`), `line_vertical_scale` (`crop.vertical_scale`), `net_name`, the ordered `characters`, `exported: true` for encoder–decoders (the Transformer engine loads TorchScript only with it), and `pero_training` (see below) |
| `model.pt`, `model.pt.cpu` | the TorchScript network (`pero_training/models/pero_network.py`). PERO loads `model.pt` on GPUs and `model.pt.cpu` on the CPU. |
| `bundle.json`, `model.safetensors` | the inference bundle of the same model |

PERO ignores the `pero_training` section. It records:

- the version, and the tested pero-ocr version;
- `checkpoint_scripted_on` (see "GPU file" below);
- the model's `text` settings, used by `evaluate model`;
- the `cropper` (`curved-arc@1`);
- the `model_type` (`ctc` or `encoder_decoder`), and for encoder–decoders `decoder_max_length` (the
  model's token limit, used by `evaluate model --preset pero-unbounded`);
- `page_parser`: the page-parser settings the model needs, by section: `LINE_CROPPER` (see
  [Page cropping in PERO OCR](#page-cropping-in-pero-ocr)) and, for encoder–decoders,
  `OCR: {METHOD: pytorch_ocr-transformer}`, which selects the Transformer engine.

`model export` prints `page_parser` too.

### CTC engine

The engine pads every batch with zeros. Lines start 32 px from the left. The width is the widest line
of the batch rounded up to a multiple of 32, plus 32 px on each side. The engine caps that padded width
at 480 px × its batch size (8 by default, which is what PERO's page parser uses: 3,840 px), and
truncates wider inputs with a warning. It then converts the input to float in [0, 1] (BGR) and calls
`model(x)` with `x` of shape `[N, 3, H, W]`. The network returns logits `[N, characters + 1, W / 4]`
with the blank last. The engine decodes them greedily over all frames, padding included.

**GPU file.** When the writing interpreter has a GPU, `model.pt` is scripted on it (for every model;
it matters for recurrent layers). The recurrent
weights are then flattened into cuDNN's buffer layout, and the file keeps that layout. Without it,
cuDNN repacks the weights on every call (PyTorch warns *"RNN module weights are not part of single
contiguous chunk of memory"*). PERO's own models are stored the same way. The layout is cuDNN's and may
change between versions, so it is produced by the GPU, not imitated. Without a GPU, `model.pt` is a copy
of the CPU file; `model export` warns for recurrent models, and `ocr_engine.json` records
`checkpoint_scripted_on: cpu`. On an
RTX 4090 with the model below, PERO ran 390 lines/s with the CPU-written file and 450 lines/s with the
GPU-written one (453 lines/s for PERO's universal model).

The exported network is rebuilt from the bundle by `pero_training/models/pero_network.py`. That module
imports only torch and the standard library (it also reads safetensors itself, because the pero-ocr
environment does not have the safetensors package), so that environment can run it as a script. It
processes the full input width without masking, which is exactly what the native model computes for a
single line that fills its batch (see [models](models.md)).

### Transformer engine

Encoder–decoder models ([models](models.md#encoderdecoder)) are exported for
`TransformerEngineLineOCR`, which the page parser uses with `[OCR] METHOD = pytorch_ocr-transformer`:

```ini
[OCR]
METHOD = pytorch_ocr-transformer
OCR_JSON = ocr_engine.json
```

The engine batches and pads lines as the CTC engine does (32 px from the left, multiple of 32, plus
32 px), caps the padded width at 480 px × its batch size (16 by default, which PageOCR uses: 7,680 px),
and centres inputs narrower than 1,088 px in 1,088 px of zeros. It divides the uint8 input by 255 and
calls the network's methods:

- `encode(x)` and `adapt(encoded)` once per batch;
- `decode_step(encoded, labels)` with the labels so far, starting with the boundary token
  (`characters` + 0), at most 210 times, taking the argmax each time, until every line has produced the
  boundary. A line is cut at 210 tokens. The network returns logits `[N, characters + 2]` (text,
  boundary, padding); produced padding is skipped. Beam search (`BEAM_SIZE`) uses the same methods.

PERO's engines know nothing of per-line widths, so our network (`PeroEncoderDecoderNetwork`) recovers
them: `encode` finds each line's first and last column with a nonzero value, shifts the line to the
left edge and runs the native backbone (with its masking), encoder and decoder on that range alone.
The encoded tensor `[T, N, D + 1]` carries each visual token's validity as its last feature, so
`decode_step` masks the padding exactly as native inference does. A line without any visual token
(narrower than half the stride, or entirely black) gets only the boundary token, so it ends at once
with no text, as in native decoding. The engine therefore transcribes a line as native greedy decoding
does (up to float rounding), whatever its batch, padding or centring, under one condition that the
unmodified interface imposes: the crop's first and last columns must not be entirely black (zero in
every channel and row). Such edge columns cannot be told apart from the engine's padding and are
dropped, which shifts or narrows the line the network sees; an entirely black crop yields no text
(native inference would read its full width). Real crops practically never have them.

No `max_line_width` is written, so PERO does not split long lines into overlapping parts (its own
Transformer models use 1,800 px with overlap merging); lines are read whole up to the width cap.

### Compatibility

Only models that PERO can run as trained are exported. Anything else is refused with the reasons
(`pero_compatibility(config)`):

- BGR channel order;
- `crop.mode: line_height`, no horizontal padding and no smoothing (the geometry of PERO's cropper);
- `crop.height` equal to `preprocessing.line_height` (PERO crops lines at the model height);
- CTC models: horizontal stride 4 (PERO assumes 4 columns per frame); encoder frame counts that are a
  multiple of `2^(scales − 1)` for every engine input (at most 4 encoder scales); the multiscale LSTM or
  GRU, with or without final layers, or no encoder (the Transformer encoder is native-only for CTC);
- encoder–decoder models: the Transformer encoder or no encoder (any stride).

## Page cropping in PERO OCR

`ocr_engine.json` does not set how PERO crops pages. PERO's page parser crops lines with its own cropper
(`EngineLineCropper`), configured in the `[LINE_CROPPER]` section of the page-parser config. That section
has to match the model; `ocr_engine.json` records the values under `pero_training.page_parser`:

```ini
[LINE_CROPPER]
LINE_HEIGHT = 48      # preprocessing.line_height (= line_px_height)
LINE_SCALE = 1.15     # crop.vertical_scale (= line_vertical_scale)
INTERP = 2            # PERO's default, 0, fails on some lines (see below)
```

Our cropper (`curved-arc@1`, `pero_training/prepare/transform.py`) and PERO's cut the same band around
the baseline with the same `line_height` geometry, but they are different implementations. The known
differences:

- **Horizontal sampling density.** PERO takes `LINE_HEIGHT / scaled height` columns per page pixel; we
  take `(height − 1) / scaled height`. PERO's crops are therefore about 1/47 (2%) wider at height 48.
- **Baseline interpolation.** With `INTERP = 0` (cubic interpolation through the baseline points,
  PERO's default), PERO's crops are broken for some lines; widths were off by up to 695 px in the
  comparison below. `INTERP = 2` (a quadratic fit) matches our crops.
- **Curved lines.** PERO's sampling direction is not perpendicular to the baseline where the baseline
  departs from its chord: `get_crop_inputs` uses `(−d_y, d_x)` as the normal of the tangent
  `(d_x, −d_y)`. Curved lines are therefore sheared by about twice the local angle; ours stay upright.
  Straight and slightly curved lines are unaffected.
- **Lines without heights.** Both croppers estimate the heights from the line polygon, with different
  methods.

Comparison on the 41 validation pages of the Brno handwriting set (705 lines with `heights_v2` and a
transcription), `LINE_HEIGHT 48`, `LINE_SCALE 1.15`, made with `benchmarks/compare_croppers.py`.
Transcripts are from the unmodified PERO OCR 0.8.0 on the GPU; CER is diplomatic, NFC:

| | PERO crops, `INTERP 0` | PERO crops, `INTERP 2` | our crops |
| --- | --- | --- | --- |
| width difference vs ours: mean / max | 19.5 / 695 px | 7.9 / 16 px (1.7%) | — |
| CER, PERO's universal model (trained on PERO crops) | 6.65% | 4.15% | 4.22% |
| CER, a model fine-tuned on our crops | 6.31% | 3.81% | 3.91% |

Resized to the same width, our crops and PERO's `INTERP 2` crops differ by 2.5–3 grey levels on average
(spot check), with no vertical offset. `tests/test_export.py::test_crops_resemble_pero_page_crops` runs
both croppers on synthetic pages (straight and curved). It checks the vertical geometry (row profiles:
correlation above 0.99 and the same centre row) and the width ratio. A wrong `LINE_SCALE` fails it.
Pixel-exact parity is not a goal.

## Evaluation presets

```bash
pero-training evaluate model MODEL DATASET --split test --output eval/ \
    [--preset native|pero-0.8.0|pero-unbounded] [--pero-batch-size 8]
```

| Preset | Input | Default for |
| --- | --- | --- |
| `native` | whole lines, batch padding masked: as in validation | checkpoints, bundles |
| `pero-0.8.0` | the engine's input layout (32 px zero padding on both sides, width rounded up to a multiple of 32; CTC: all frames decoded; Transformer: centred in 1,088 px, greedy decoding from the boundary token) and its limits: the width cap of 480 px × `--pero-batch-size` (default: the engine's, 8 for CTC = 3,840 px, 16 for the Transformer = 7,680 px) and, for encoder–decoders, 210 tokens per line | `ocr_engine.json` |
| `pero-unbounded` | the same layout without the limits (encoder–decoders: the model's `decoder.max_length` tokens, also for engines exported here; 512 for engines exported elsewhere) | — |

Checkpoints and bundles run with any preset; the PERO presets use the model's engine-layout network
in-process. `ocr_engine.json` runs only with the PERO presets, and only with a torch that still loads
TorchScript (< 2.16). Supported engines are CTC networks called as `model(x)` and exported Transformer
networks with `encode` / `adapt` / `decode_step` (told apart by `decode_step`), which covers legacy PERO
models such as the universal ones. Engines that need a writing-style embedding input (`embed_num` /
`embed_id`) are rejected.

Transformer engines with `max_line_width` (PERO's own Transformer models set 1,800 px): the real engine
splits wider lines into overlapping parts and merges their transcriptions. That is not emulated
(windowed inference is #10), so `pero-0.8.0` refuses such engines rather than give a misleading
comparison. `pero-unbounded` reads whole lines and records the ignored value as
`inference.ignored_max_line_width`. For a faithful comparison, run PERO OCR and score its transcripts
with `evaluate predictions`.

Settings are enforced, not just recorded:

- The PERO presets run in fp32, like the engine. Any other `--precision` is an error.
- Engines read BGR. A config asking for RGB is an error.
- An engine exported here is evaluated with its model's text normalization, from
  `pero_training.text`. Overriding `text.*` for it is an error.
- Engines exported elsewhere take the normalization from `-c`/`-o`.

`metrics.json` records what ran under `inference`: `preset`, `precision`, `channel_order`,
`normalization_source`, `input`, `max_input_width`, and `truncated_lines`; for encoder–decoders also
`max_output_tokens` and `unterminated_lines` (lines cut by the token limit). Lines whose padded input
exceeds the cap are truncated as in the engine and counted, never silently.

Each of our batches is one network call, while the engine batches lines by width itself. CTC transcripts
can therefore differ slightly from a real PERO run because of the right padding (7 of 705 lines below);
encoder–decoders exported here are independent of the batch. Final
evaluation for deployment should include actual PERO inference: run PERO OCR and score its transcripts
with `evaluate predictions` ([evaluation](evaluation.md)). Windowed inference of long lines (overlap,
merging) belongs to #10.

## Parity

What we check:

- **Network**: the network rebuilt from the bundle equals the native model on engine inputs, for every
  supported encoder, on CPU and CUDA. The TorchScript file equals that network (with torch < 2.16). See
  `tests/test_export.py`.
- **Unmodified engine**: `tests/test_export.py::test_freshly_trained_model_runs_in_unmodified_pero_ocr`
  trains a small model with the trainer and exports it. It then runs the export in a separate
  pero-ocr 0.8.0 environment through `tests/pero_engine/run_engine.py`, which imports only `pero_ocr`.
  - With one line per call, the engine's logits and transcripts must equal ours.
  - With the engine's own batching, its transcripts are scored by the shared evaluator.
  - The test runs on the CPU, and also on the GPU when both environments have CUDA. There it also
    checks that the engine prints no repacking warning.
  - The runner disables TF32 for this comparison (`--no-tf32`, see below).
- **Encoder–decoders**: the engine network equals the native model on the Transformer engine's input
  (centred in 1,088 px) for the Transformer and identity encoders, on CPU and CUDA, and so do the greedy
  transcripts; the TorchScript file gives the same transcripts.
  `test_freshly_trained_encoder_decoder_runs_in_unmodified_pero_ocr` trains a small encoder–decoder,
  exports it and runs it in `TransformerEngineLineOCR` (`run_engine.py --transformer`): line by line and
  with the engine's batching its transcripts must equal native greedy decoding, and its logits for the
  produced tokens the native decoder's (to 10⁻⁴). On real data, with the small reference model: on the
  705 Brno validation lines (a model trained from scratch on Brno) and 300 unseen rendered lines (a model
  trained on rendered text, 1.52% CER both as `native` and as `pero-0.8.0`), PERO's engine on the GPU
  and on the CPU, with its own batching, gave transcripts identical to native inference on every line.
- **Width cap**: `test_width_cap_matches_the_engine` passes the engine a line wider than its cap. The
  engine's truncated logits must equal those of the `pero-0.8.0` recognizer, and `pero-unbounded` reads
  the whole line.
- **Page cropping**: see [Page cropping in PERO OCR](#page-cropping-in-pero-ocr).

The tests that need PERO run when `PERO_OCR_PYTHON` points to the Python of a pero-ocr install. The CI
job `pero-ocr` provides one:

```bash
uv venv --python 3.12 /path/to/pero-env
VIRTUAL_ENV=/path/to/pero-env uv pip install "pero-ocr==0.8.0" "torch==2.13.*" torchvision \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu
PERO_OCR_PYTHON=/path/to/pero-env/bin/python uv run pytest tests/test_export.py
```

pero-ocr 0.8.0 requires `torch<2.14`, so it cannot share this project's environment. The tests write
the TorchScript file with that interpreter, as `--python` does.

Measured with a CTC model fine-tuned from the universal PERO model on the 705 validation lines of the
Brno set (BF16 training; dataset crops):

| Inference | CER | Compared with PERO on the CPU |
| --- | --- | --- |
| PERO OCR 0.8.0 on the CPU, the engine's own batching | 3.80% | — |
| PERO OCR 0.8.0 on the GPU (RTX 4090), the engine's own batching | 3.81% | 1 line differs |
| `evaluate model ocr_engine.json` (`pero-0.8.0`, our batches) | 3.80% | 7 lines differ |
| `evaluate model` on the bundle (`native`) | 3.95% | 149 lines differ |

With one line per call, PERO's logits equal those of our network to at most 1.0·10⁻³ on all 705 lines
(CPU, and GPU without TF32).

The native model sees each line with zero padding only to the right. The engine adds 32 px of zeros on
the left as well, pads every line to the batch width, and then decodes the padding frames too. The model
saw such inputs neither in training nor in validation, and transcripts differ accordingly (here the
engine is slightly better). Within the engine, batching changes a few transcripts because the batch
width changes the right padding. The remaining logit differences between the engine and our recognizer
come from the PyTorch versions (2.13 vs 2.14) and thread counts.

**TF32 on GPUs.** cuDNN computes float32 convolutions in TF32 by default on Ampere and newer GPUs. PERO
does not change that, so on such GPUs its logits differ from exact float32 by up to about 0.5 for this
model, the same as our own network's GPU logits do. Transcripts are hardly affected (1 of 705 lines
above). Without TF32, GPU and CPU agree to 10⁻³.
