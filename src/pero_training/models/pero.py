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

:func:`export_pero_engine` writes such an engine from a CTC model: the bundle, and the TorchScript network
of :mod:`pero_training.models.pero_network` (TorchScript needs torch < 2.16; the file can be written by the
pero-ocr environment's Python). :func:`pero_compatibility`
lists the settings PERO cannot reproduce. :class:`PeroEngineRecognizer` runs any exported PERO CTC engine
(also legacy ones, e.g. the universal models) inference-only with the engine's input layout, so the
shared evaluator can score it. See docs/export.md.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

import pero_training
from pero_training.config import Config
from pero_training.contracts import LineBatch
from pero_training.data.writing import write_json_atomic
from pero_training.evaluation import Prediction
from pero_training.models import pero_network
from pero_training.models.bundle import staged_directory, write_bundle
from pero_training.models.checkpoint import CheckpointError
from pero_training.models.ctc import CtcModel, CtcOutput, greedy_decode
from pero_training.text.tokenizer import CharTokenizer

PERO_OCR_VERSION = "0.8.0"  # the tested revision
LINE_PADDING = 32  # px left and right of every line in the engine's input
WIDTH_MULTIPLE = 32  # the engine's batch width (without padding) is a multiple of this
SUBSAMPLING = 4  # the engine assumes 4 input columns per output frame
#: PytorchEngineLineOCR caps its padded input at 480 px per line of its batch size (default 8, which
#: PERO's PageOCR uses) and truncates wider inputs.
WIDTH_PER_BATCH_LINE = 480
DEFAULT_BATCH_SIZE = 8
#: The page-parser [LINE_CROPPER] INTERP that matches our cropper best (docs/export.md).
RECOMMENDED_INTERP = 2
ENGINE_FILE = "ocr_engine.json"
CHECKPOINT_FILE = "model.pt"

#: Inference presets of `evaluate model` (docs/export.md): ``native`` runs the model as in validation
#: (whole lines, batch padding masked); ``pero-0.8.0`` uses the engine's input layout and its width cap;
#: ``pero-unbounded`` the same layout without the cap.
PRESETS = ("native", "pero-0.8.0", "pero-unbounded")


class ExportError(ValueError):
    pass


def max_input_width(batch_size: int = DEFAULT_BATCH_SIZE) -> int:
    """The engine's cap on its padded input width for a given engine batch size."""
    return WIDTH_PER_BATCH_LINE * batch_size


def network_problems(config: Config) -> list[str]:
    """Reasons why the model of ``config`` cannot run in the engine's input layout (empty: it can)."""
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
    return problems


def pero_compatibility(config: Config) -> list[str]:
    """Reasons why a model with ``config`` cannot be exported to the PERO engine (empty: compatible)."""
    problems = network_problems(config)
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


def page_parser_settings(config: Config) -> dict[str, Any]:
    """The PERO page-parser ``[LINE_CROPPER]`` settings for a model: PERO crops pages with its own
    cropper, configured there and not by ``ocr_engine.json`` (docs/export.md)."""
    return {
        "LINE_HEIGHT": config.preprocessing.line_height,
        "LINE_SCALE": config.crop.vertical_scale,
        "INTERP": RECOMMENDED_INTERP,
    }


def export_pero_engine(
    directory: str | Path,
    config: Config,
    tokenizer: CharTokenizer,
    model: CtcModel,
    info: dict[str, Any] | None = None,
    python: str | Path | None = None,
) -> Path:
    """Write a PERO OCR engine (``ocr_engine.json``, ``model.pt``, ``model.pt.cpu``) into ``directory``,
    together with the native inference bundle of the same model. ``directory`` must not exist or be
    empty; the export is staged next to it and moved into place only when complete, so a failed export
    leaves nothing behind. Raises :class:`ExportError` for configs the engine cannot reproduce
    (:func:`pero_compatibility`).

    The TorchScript file is written by ``python`` (the interpreter of another environment, typically the
    pero-ocr one, so the file is written by the torch that will load it) running
    :mod:`pero_training.models.pero_network`, or in this process when ``python`` is None, which needs a
    torch with TorchScript (< 2.16). ``model.pt`` is scripted on a GPU when that interpreter has one (it
    then keeps cuDNN's recurrent weight layout; ``checkpoint_scripted_on`` in ``ocr_engine.json``)."""
    problems = pero_compatibility(config)
    if problems:
        raise ExportError("the model cannot be exported to PERO OCR: " + "; ".join(problems))
    if python is None and not hasattr(torch.jit, "script"):
        raise ExportError(
            f"torch {torch.__version__} has no TorchScript (removed in 2.16): pass the Python of an "
            "environment with torch < 2.16, e.g. the pero-ocr one (--python)"
        )
    with staged_directory(directory) as root:
        write_bundle(root, config, tokenizer, model, info)
        checkpoint = root / CHECKPOINT_FILE
        if python is not None:
            command = [str(python), "-I", pero_network.__file__, str(root), str(checkpoint)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise ExportError(f"writing TorchScript with {python} failed:\n{result.stderr[-2000:]}")
            device = result.stdout.split()[-1]
        else:
            device = pero_network.script_bundle(root, checkpoint)
        write_json_atomic(
            root / ENGINE_FILE,
            {
                "checkpoint": CHECKPOINT_FILE,
                "line_px_height": config.preprocessing.line_height,
                "line_vertical_scale": config.crop.vertical_scale,
                "net_name": f"pero_training.ctc ({pero_training.__version__})",
                "characters": list(tokenizer.vocabulary.symbols),
                "pero_training": {
                    "version": pero_training.__version__,
                    "tested_pero_ocr": PERO_OCR_VERSION,
                    # cuda: model.pt keeps cuDNN's recurrent weight layout; cpu: it is the CPU file
                    "checkpoint_scripted_on": device,
                    "text": config.text.model_dump(mode="json"),
                    "cropper": config.crop.cropper,
                    "page_parser": {"LINE_CROPPER": page_parser_settings(config)},
                },
            },
        )
    return Path(directory)


def engine_input(images: torch.Tensor, height: int) -> torch.Tensor:
    """The engine's input for a batch of model-input lines ``[N, 3, H, W]`` (float, zero beyond each
    line): the batch width rounded up to a multiple of 32, then 32 px of zeros on each side."""
    if images.shape[2] != height:
        raise ValueError(f"lines must be {height} px high, got {images.shape[2]}")
    width = -(-images.shape[3] // WIDTH_MULTIPLE) * WIDTH_MULTIPLE + 2 * LINE_PADDING
    x = images.new_zeros(images.shape[0], 3, height, width)
    x[:, :, :, LINE_PADDING : LINE_PADDING + images.shape[3]] = images
    return x


def network_from_model(config: Config, model: CtcModel) -> pero_network.PeroCtcNetwork:
    """The engine-layout network of a native model (eager, same weights, eval mode, on its device)."""
    problems = network_problems(config)
    if problems:
        raise ExportError("the model cannot run in the PERO engine layout: " + "; ".join(problems))
    network = pero_network.PeroCtcNetwork(config.model.model_dump(mode="json"), model.classes)
    network.load_state_dict(pero_network.network_state(model.state_dict()))
    return network.to(next(model.parameters()).device).eval()


def engine_metadata(engine: str | Path) -> dict[str, Any]:
    """The ``pero_training`` section of an ``ocr_engine.json`` (empty for engines exported elsewhere)."""
    data = json.loads(Path(engine).read_text(encoding="utf-8"))
    return dict(data.get("pero_training") or {})


class PeroEngineRecognizer:
    """Runs a PERO OCR CTC network (an exported engine, :meth:`load`, or a native model's
    :func:`network_from_model`) in the engine's input layout, as a
    :class:`~pero_training.evaluation.Recognizer`: one network call per batch, greedy decoding over all
    frames. With ``max_width`` the padded input is cut to that width, as the engine does
    (:func:`max_input_width`); ``truncated`` counts the lines that lost content. The engine batches lines
    by width itself, so its results may differ slightly where its batches differ. Inference only."""

    def __init__(
        self,
        network: Callable[[torch.Tensor], torch.Tensor],
        characters: Sequence[str],
        height: int,
        device: str | torch.device = "cpu",
        max_width: int | None = None,
    ) -> None:
        self.network = network
        self.characters = characters
        self.height = height
        self.device = torch.device(device)
        self.max_width = max_width
        self.truncated = 0

    @classmethod
    def load(
        cls, engine: str | Path, device: str | torch.device = "cpu", max_width: int | None = None
    ) -> PeroEngineRecognizer:
        """The engine of an ``ocr_engine.json`` (needs a torch that loads TorchScript, i.e. < 2.16).
        Supported: CTC networks called as ``model(x)``; engines that need a writing-style embedding input
        (``embed_num``/``embed_id``) are not."""
        path = Path(engine)
        config = json.loads(path.read_text(encoding="utf-8"))
        if "embed_num" in config or "embed_id" in config:
            raise CheckpointError(f"{path}: engines with an embedding-ID input are not supported")
        checkpoint = Path(config["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = path.parent / checkpoint
        device = torch.device(device)
        if device.type == "cpu":  # as the engine: on the CPU it loads `<checkpoint>.cpu`
            checkpoint = Path(f"{checkpoint}.cpu")
        jit: Any = torch.jit  # untyped in torch < 2.16, absent from 2.16
        if not hasattr(jit, "load"):
            raise CheckpointError(
                f"torch {torch.__version__} cannot load TorchScript engines (removed in 2.16); "
                "run PERO OCR and score its transcripts with `evaluate predictions`"
            )
        network = jit.load(str(checkpoint), map_location=device).eval()
        return cls(network, config["characters"], int(config["line_px_height"]), device, max_width)

    def logits(self, batch: LineBatch) -> torch.Tensor:
        """Logits ``[N, C + 1, W']`` of the engine's input for ``batch`` (float images on the device)."""
        x = engine_input(batch.images.to(self.device), self.height)
        if self.max_width is not None and x.shape[3] > self.max_width:
            x = x[:, :, :, : self.max_width]
            self.truncated += int((batch.context_widths() + LINE_PADDING > self.max_width).sum())
        with torch.no_grad():
            logits: torch.Tensor = self.network(x)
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
