"""Export of CTC models to the PERO OCR line engine, and exported PERO engines as reference recognizers.

Tested against **pero-ocr 0.8.0** (``pero_ocr.ocr_engine.pytorch_ocr_engine.PytorchEngineLineOCR``), whose
contract is:

* The engine reads ``ocr_engine.json``: ``checkpoint`` (relative to the JSON file), ``line_px_height``,
  ``line_vertical_scale`` (used by its line cropper), ``net_name`` and the ordered ``characters``.
* It loads the checkpoint with ``torch.jit.load``; on the CPU it loads ``<checkpoint>.cpu`` instead.
* Line crops (BGR, ``line_px_height`` rows) are batched by width, placed 32 px from the left into a
  zero tensor whose width is the batch's widest line rounded up to a multiple of 32, plus 32 px on each
  side, converted to float in [0, 1] and passed as ``model(x)`` with ``x`` ``[N, 3, H, W]``.
* The model returns logits ``[N, characters + 1, W / 4]`` with the blank last; the engine decodes them
  greedily over all frames, the padding included.

:func:`export_pero_engine` writes such an engine from a CTC model: a TorchScript network that shares the
trained layers and processes the full input width without masking, which is what the trained model does
for a batch of one full-width line (see `pero_training.models.backbone`). :func:`pero_compatibility`
lists the settings PERO cannot reproduce. :class:`PeroEngineRecognizer` runs any exported PERO CTC engine
(also legacy ones, e.g. the universal models) inference-only with the engine's input layout, so the
shared evaluator can score it. See docs/export.md.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

import pero_training
from pero_training.config import Config
from pero_training.contracts import LineBatch
from pero_training.data.writing import write_json_atomic
from pero_training.evaluation import Prediction
from pero_training.models.bundle import save_bundle
from pero_training.models.ctc import CtcModel, CtcOutput, greedy_decode
from pero_training.models.sequence import MultiscaleRecurrent
from pero_training.text.tokenizer import CharTokenizer

PERO_OCR_VERSION = "0.8.0"  # the tested revision
LINE_PADDING = 32  # px left and right of every line in the engine's input
WIDTH_MULTIPLE = 32  # the engine's batch width (without padding) is a multiple of this
SUBSAMPLING = 4  # the engine assumes 4 input columns per output frame
ENGINE_FILE = "ocr_engine.json"
CHECKPOINT_FILE = "model.pt"


class ExportError(ValueError):
    pass


def pero_compatibility(config: Config) -> list[str]:
    """Reasons why a model with ``config`` cannot be exported to the PERO engine (empty: compatible)."""
    problems = []
    model = config.model
    stride = 1
    for block in model.backbone.blocks:
        stride *= block.pool[1]
    if stride != SUBSAMPLING:
        problems.append(f"horizontal stride {stride}: the engine assumes {SUBSAMPLING}")
    if model.encoder.type == "multiscale_rnn":
        frames_multiple = 2 ** (model.encoder.scales - 1)
        if (WIDTH_MULTIPLE // SUBSAMPLING) % frames_multiple:
            problems.append(
                f"encoder scales {model.encoder.scales}: frame counts must be multiples of "
                f"{frames_multiple}, the engine guarantees multiples of {WIDTH_MULTIPLE // SUBSAMPLING}"
            )
    if config.preprocessing.channel_order != "bgr":
        problems.append("preprocessing.channel_order must be bgr (the engine feeds BGR)")
    crop = config.crop
    if crop.mode != "line_height":
        problems.append(f"crop.mode {crop.mode}: the engine's cropper implements line_height only")
    if crop.horizontal_padding or crop.smoothing_sigma:
        problems.append("crop.horizontal_padding and crop.smoothing_sigma must be 0 (the engine's cropper)")
    if crop.height != config.preprocessing.line_height:
        problems.append(
            f"crop.height {crop.height} differs from preprocessing.line_height "
            f"{config.preprocessing.line_height}; the engine crops lines at the model input height"
        )
    return problems


class PeroCtcNetwork(nn.Module):
    """The full-width inference network of a :class:`CtcModel` (shares its layers): ``[N, 3, H, W]`` →
    logits ``[N, C, W / stride]``. Valid for widths whose frame count is a multiple of the encoder's
    pooling factor (guaranteed by the engine for compatible configs); scriptable with TorchScript."""

    def __init__(self, model: CtcModel) -> None:
        super().__init__()
        self.blocks_2d = model.backbone.layers
        encoder = model.encoder
        self.multiscale = isinstance(encoder, MultiscaleRecurrent)
        self.scales = nn.ModuleList(encoder.layers if isinstance(encoder, MultiscaleRecurrent) else [])
        final = encoder.final_layer if isinstance(encoder, MultiscaleRecurrent) else None
        self.final = nn.ModuleList([final] if final is not None else [])
        self.hidden = encoder.output_size
        self.output_layer = model.output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.blocks_2d(x).amax(dim=2).transpose(1, 2)  # [N, T, D]
        if self.multiscale:
            result = torch.zeros(
                features.shape[0],
                features.shape[1],
                self.hidden,
                dtype=features.dtype,
                device=features.device,
            )
            scaled = features
            factor = 1
            for number, layer in enumerate(self.scales):
                if number > 0:
                    scaled = nn.functional.max_pool1d(scaled.transpose(1, 2), 2).transpose(1, 2)
                    factor = factor * 2
                output, _ = layer(scaled)
                result = result + output.repeat_interleave(factor, dim=1)
            for layer in self.final:
                result, _ = layer(result)
            features = result
        logits: torch.Tensor = self.output_layer(features.transpose(1, 2))
        return logits


def export_pero_engine(
    directory: str | Path,
    config: Config,
    tokenizer: CharTokenizer,
    model: CtcModel,
    info: dict[str, Any] | None = None,
) -> Path:
    """Write a PERO OCR engine (``ocr_engine.json``, ``model.pt``, ``model.pt.cpu``) into ``directory``,
    together with the native inference bundle of the same model. Raises :class:`ExportError` for configs
    the engine cannot reproduce (:func:`pero_compatibility`)."""
    problems = pero_compatibility(config)
    if problems:
        raise ExportError("the model cannot be exported to PERO OCR: " + "; ".join(problems))
    root = Path(directory)
    save_bundle(root, config, tokenizer, model, info)
    network = PeroCtcNetwork(copy.deepcopy(model)).cpu().eval()  # leaves the caller's model in place
    scripted = torch.jit.script(network)
    scripted.save(str(root / CHECKPOINT_FILE))  # type: ignore[no-untyped-call]
    # The engine loads `<checkpoint>.cpu` on the CPU; a scripted network is device-independent.
    shutil.copyfile(root / CHECKPOINT_FILE, root / f"{CHECKPOINT_FILE}.cpu")
    write_json_atomic(
        root / ENGINE_FILE,
        {
            "checkpoint": CHECKPOINT_FILE,
            "line_px_height": config.preprocessing.line_height,
            "line_vertical_scale": config.crop.vertical_scale,
            "net_name": f"pero_training.ctc ({pero_training.__version__})",
            "characters": list(tokenizer.vocabulary.symbols),
            "exported": True,
            "pero_training": {"version": pero_training.__version__, "tested_pero_ocr": PERO_OCR_VERSION},
        },
    )
    return root


def engine_input(images: torch.Tensor, height: int) -> torch.Tensor:
    """The engine's input for a batch of model-input lines ``[N, 3, H, W]`` (float, zero beyond each
    line): the batch width rounded up to a multiple of 32, then 32 px of zeros on each side."""
    if images.shape[2] != height:
        raise ValueError(f"lines must be {height} px high, got {images.shape[2]}")
    width = -(-images.shape[3] // WIDTH_MULTIPLE) * WIDTH_MULTIPLE + 2 * LINE_PADDING
    x = images.new_zeros(images.shape[0], 3, height, width)
    x[:, :, :, LINE_PADDING : LINE_PADDING + images.shape[3]] = images
    return x


class PeroEngineRecognizer:
    """Runs an exported PERO OCR CTC engine (``ocr_engine.json``) like the engine does, as a
    :class:`~pero_training.evaluation.Recognizer`: one engine call per batch (the engine batches lines by
    width itself, so results may differ slightly when its batches differ), greedy decoding over all frames.
    Inference only."""

    def __init__(self, engine: str | Path, device: str | torch.device = "cpu") -> None:
        path = Path(engine)
        self.config = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = Path(self.config["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = path.parent / checkpoint
        self.device = torch.device(device)
        if self.device.type == "cpu" and Path(f"{checkpoint}.cpu").exists():
            checkpoint = Path(f"{checkpoint}.cpu")
        self.network = torch.jit.load(  # type: ignore[no-untyped-call]
            str(checkpoint), map_location=self.device
        ).eval()
        self.characters: Sequence[str] = self.config["characters"]
        self.height = int(self.config["line_px_height"])

    def logits(self, batch: LineBatch) -> torch.Tensor:
        """Logits ``[N, C + 1, W']`` of the engine's input for ``batch`` (float images on the device)."""
        with torch.no_grad():
            logits: torch.Tensor = self.network(engine_input(batch.images.to(self.device), self.height))
        return logits

    def __call__(self, batch: LineBatch) -> Sequence[Prediction]:
        logits = self.logits(batch).transpose(1, 2).float()
        if logits.shape[-1] != len(self.characters) + 1:
            raise ValueError(
                f"the network has {logits.shape[-1]} classes for {len(self.characters)} characters"
            )
        lengths = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.int64)
        output = CtcOutput(logits, lengths, float(SUBSAMPLING), SUBSAMPLING / 2 - LINE_PADDING)
        return [
            Prediction("".join(self.characters[i] for i in line.ids), line.confidence)
            for line in greedy_decode(output)
        ]
