# Export

```bash
pero-training model export runs/first/checkpoints/best.pt --output models/first             # inference bundle
pero-training model export runs/first/checkpoints/best.pt --format pero-ocr --output models/first-pero \
    --python /path/to/pero-env/bin/python                                                    # PERO OCR engine
pero-training model export runs/first/checkpoints/best.pt --format hf --output models/first-hf  # Hugging Face
```

A **bundle** is the native format. A **PERO OCR engine** also holds the bundle, and the unmodified
[PERO OCR](https://github.com/DCGM/pero-ocr) 0.8.0 loads it as a CTC or Transformer line engine
([decision 0003](decisions/0003-pero-compatibility.md)). The output directory must be new or empty and appears only
when the export is complete.

**`--python`** names an environment that writes the TorchScript file, normally the
[pero-ocr one](#testing-against-pero-ocr). PyTorch 2.16 removed TorchScript, and pero-ocr 0.8.0 needs
`torch<2.14`. Without the option the file is written in-process, which needs torch < 2.16. Use a machine with a GPU:
otherwise PERO runs recurrent models about 13% slower on GPUs, and the export warns.

## Inference bundle

| File | Content |
|---|---|
| `bundle.json` | format version, model type, the `model`, `preprocessing`, `text` and `crop` sections, tokenizer, SHA-256 of the weights, source checkpoint and step |
| `model.safetensors` | weights |

`load_model(path)` checks the version and checksum and rebuilds the model. The `crop` section describes the training
data; the trainer [checks that](training.md#dataset-mixtures).

## Hugging Face

`--format hf` writes a [Transformers](https://huggingface.co/docs/transformers) directory: `config.json` (model type
`pero_ocr`, holding the same inference sections and tokenizer as a bundle) and `model.safetensors`. It needs the
optional extra `hf` (transformers 5; tested with 5.0.0 and 5.27.1). All model types work. pero-training is not on
PyPI: in a checkout run `uv sync --extra hf`; elsewhere, e.g. to load an exported model,
`pip install "pero-training[hf] @ git+https://github.com/michal-hradis/pero_training"`.

```python
import pero_training.hf  # registers the model type with the Auto API: no remote code
from pero_training.hf import PeroOcrProcessor
from transformers import AutoModel

model = AutoModel.from_pretrained("models/first-hf")  # a local directory or a Hub ID
processor = PeroOcrProcessor.from_pretrained("models/first-hf")
inputs = processor(line_images)  # RGB uint8 arrays [H, W, 3] or PIL images, one per text line
texts = processor.batch_decode(model.transcribe(**inputs))
```

- **Inputs:** the processor resizes each line crop to the model's line height, keeping its aspect ratio, with the
  code of training and evaluation. The crops must be cut like the training data (the `crop` section in
  `config.json`, [data preparation](data-preparation.md)).
- **`model.transcribe`** decodes greedily like the native recognizers and returns token IDs and confidences.
  `model(pixel_values, widths, decoder_input_ids=...)` returns the logits (`decoder_input_ids` only for
  autoregressive models).
- **Parity:** weights, preprocessing and transcriptions equal the native model's (`tests/test_hf.py`).
- Upload with `model.save_pretrained` / `push_to_hub`, or copy the directory. Users install pero-training to load it.
- **Not supported:** `model.generate()`, `pipeline(...)` and `AutoProcessor`. Use `transcribe` and
  `PeroOcrProcessor`; the model is not a Transformers generation model and its processor is not registered.

### Compatibility

| Model type | Native bundle | PERO OCR 0.8.0 | Transformers | vLLM |
|---|---|---|---|---|
| `ctc` | yes | yes ([conditions](#compatible-models)) | yes | no: not a generative model |
| `encoder_decoder` | yes | yes ([conditions](#compatible-models)) | yes | not supported |
| `decoder_only` | yes | no | yes | deferred (below) |

**vLLM** has not been tried. Serving `decoder_only` with it would take an out-of-tree model with its own
multimodal processor, which would have to:

- count a variable number of visual tokens per line (width / 8 for the reference model);
- support attention that is bidirectional within the visual prefix and causal for text (`prefix_attention: causal`
  avoids this);
- use per-line positions.

Transformers packaging alone does not provide this. It is worth doing only if measurements show a serving benefit
over the native batched recognizer, which already caches keys and values.

## PERO OCR engine

| File | Content |
|---|---|
| `ocr_engine.json` | PERO's engine config, plus a `pero_training` section that PERO ignores: versions, text settings, cropper, token limit and the required page-parser settings (`page_parser`) |
| `model.pt`, `model.pt.cpu` | TorchScript network (`pero_training/models/pero_network.py`) for GPU and CPU |
| `bundle.json`, `model.safetensors` | the bundle of the same model |

### Page-parser settings

`ocr_engine.json` does not control how PERO crops pages or which engine it uses. Set this in the page-parser config;
`model export` prints the values for the model:

```ini
[LINE_CROPPER]
LINE_HEIGHT = 48      # preprocessing.line_height
LINE_SCALE = 1.15     # crop.vertical_scale
INTERP = 2            # not PERO's default 0, which breaks some lines

[OCR]
METHOD = pytorch_ocr-transformer    # encoder–decoder models only
OCR_JSON = ocr_engine.json
```

### Compatible models

Models that PERO cannot run as trained are refused, with the reasons (`pero_compatibility(config)`). Required are:

- `channel_order: bgr`;
- `crop.mode: line_height`, without horizontal padding or smoothing, and `crop.height` equal to
  `preprocessing.line_height`;
- **CTC:** horizontal stride 4, and the recurrent encoder with at most 4 scales or no encoder;
- **encoder–decoder:** the Transformer encoder or no encoder, any stride.

### How the engines run a model

| | CTC engine | Transformer engine |
|---|---|---|
| Input | lines start at 32 px; width of the widest line rounded up to a multiple of 32, plus 32 px on each side | the same, and centred in 1,088 px if narrower |
| Width cap | 480 px × batch size 8 = 3,840 px, then truncated | 480 px × batch size 16 = 7,680 px |
| Network call | `model(x)` → `[N, characters + 1, W / 4]`, blank last | `encode`, `adapt`, then `decode_step` → `[N, characters + 2]` per token |
| Output limit | – | 210 tokens |

- **CTC** engines decode the padding too, so transcripts differ slightly from `native` evaluation and between batch
  compositions.
- **Encoder–decoder** exports find each line's columns again from the zero padding, so PERO transcribes as native
  greedy decoding does, in any batch. The one condition: the first and last columns of a crop must not be entirely
  black, as such columns are taken for padding.
- Exports set no `max_line_width`, so PERO does not split long lines.

## Page cropping in PERO OCR

PERO crops pages with its own implementation of the same geometry. Compared with our `curved-arc@1` cropper, its
crops are about 2% wider at height 48, and curved lines are slightly sheared. With `INTERP = 2` the accuracy is the
same within 0.1 percentage points of CER ([comparison](experiments/2026_12_25_line_cropper_comparison.md)).

## Evaluation presets

`pero-training evaluate model MODEL DATASET --preset PRESET`

| Preset | Input | Default for |
|---|---|---|
| `native` | whole lines with batch padding masked, as in validation | checkpoints, bundles |
| `pero-0.8.0` | the engine's layout and limits (table above; `--pero-batch-size` sets the width cap) | `ocr_engine.json` |
| `pero-unbounded` | the engine's layout without limits; encoder–decoders use `decoder.max_length`, or 512 for engines exported elsewhere | – |
| `windowed` | the lines of each page packed into windows, for window-trained models ([windowed inference](windows.md#windowed-inference)) | – |

- `ocr_engine.json` runs only with the PERO presets and torch < 2.16. Legacy CTC and exported Transformer engines
  work too, except those with a writing-style input (`embed_num`, `embed_id`).
- PERO presets run in fp32 and BGR only. An engine exported here uses its model's text normalization; others take it
  from `-c`/`-o`. Contradicting settings are errors.
- Engines with `max_line_width` split long lines, which is not emulated: `pero-0.8.0` refuses them, and
  `pero-unbounded` records the ignored value.
- `metrics.json` records the settings under `inference`, with `truncated_lines` and `unterminated_lines`.

**Before deployment**, run PERO OCR itself and score its transcripts with `evaluate predictions`: in one
[comparison](experiments/2026_12_25_pero_export_parity.md) native and PERO CER differed by only 0.15 points, but 149 of 705
transcripts were different.

## Testing against PERO OCR

`tests/test_export.py` trains small models, exports them and compares logits, transcripts, width caps and crops with
the unmodified engine. These tests need a separate environment:

```bash
uv venv --python 3.12 /path/to/pero-env
VIRTUAL_ENV=/path/to/pero-env uv pip install "pero-ocr==0.8.0" "torch==2.13.*" torchvision \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu
PERO_OCR_PYTHON=/path/to/pero-env/bin/python uv run --no-sync pytest tests/test_export.py tests/test_alignment.py
```

CI runs them on the CPU in the `pero-ocr` job. With CUDA in both environments they also run on the GPU. Compare
logits with TF32 disabled: cuDNN's default TF32 convolutions change them by up to about 0.5.
