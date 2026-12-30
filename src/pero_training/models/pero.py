"""Export of models to the PERO OCR line engines, and exported PERO engines as reference recognizers.

Tested against **pero-ocr 0.8.0**. CTC models go to its CTC engine
(``pero_ocr.ocr_engine.pytorch_ocr_engine.PytorchEngineLineOCR``), whose contract is:

* The engine reads ``ocr_engine.json``: ``checkpoint`` (relative to the JSON file), ``line_px_height``,
  ``line_vertical_scale`` (used by its line cropper), ``net_name`` and the ordered ``characters``.
* It loads the checkpoint with ``torch.jit.load``; on the CPU it loads ``<checkpoint>.cpu`` instead.
* Line crops (BGR, ``line_px_height`` rows) are batched by width, placed 32 px from the left into a
  zero tensor whose width is the batch's widest line rounded up to a multiple of 32, plus 32 px on each
  side, converted to float in [0, 1] and passed as ``model(x)`` with ``x`` ``[N, 3, H, W]``.
* The model returns logits ``[N, characters + 1, W / 4]`` with the blank last; the engine decodes them
  greedily over all frames, the padding included.

Encoder–decoder models go to its Transformer engine
(``pero_ocr.ocr_engine.transformer_ocr_engine.TransformerEngineLineOCR``, selected by the page parser's
``[OCR] METHOD = pytorch_ocr-transformer``):

* ``ocr_engine.json`` as above, plus ``"exported": true`` (the engine then loads TorchScript).
* Lines are batched and padded as for CTC, then centred in 1088 px of zeros if the input is narrower.
* The engine calls ``encode(x)`` and ``adapt(...)`` once per batch, then ``decode_step(encoded, labels)``
  with the labels so far (the boundary ``characters`` first) for at most 210 steps, taking the argmax
  each time, until every line has produced the boundary. The logits have ``characters + 2`` classes:
  text, boundary, padding (ignored if produced).

:func:`export_pero_engine` writes such an engine: the bundle, and the TorchScript network of
:mod:`pero_training.models.pero_network` (TorchScript needs torch < 2.16; the file can be written by the
pero-ocr environment's Python). :func:`pero_compatibility` lists the settings PERO cannot reproduce.
:class:`PeroEngineRecognizer` and :class:`PeroTransformerEngineRecognizer` run exported PERO engines
(also legacy ones, e.g. the universal models; :func:`load_engine`) or a native model's engine network
inference-only with the engine's input layout, so the shared evaluator can score them. See
docs/export.md.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

import pero_training
from pero_training.config import Config, EncoderConfig
from pero_training.contracts import LineBatch
from pero_training.data.writing import write_json_atomic
from pero_training.evaluation import Prediction
from pero_training.models import pero_network
from pero_training.models.bundle import staged_directory, write_bundle
from pero_training.models.checkpoint import CheckpointError
from pero_training.models.ctc import CtcModel, CtcOutput, greedy_decode
from pero_training.models.factory import OcrModel
from pero_training.text.tokenizer import CharTokenizer

PERO_OCR_VERSION = "0.8.0"  # the tested revision
LINE_PADDING = 32  # px left and right of every line in the engine's input
WIDTH_MULTIPLE = 32  # the engine's batch width (without padding) is a multiple of this
SUBSAMPLING = 4  # the engine assumes 4 input columns per output frame
#: The engines cap their padded input at 480 px per line of their batch size and truncate wider inputs.
#: PERO's PageOCR leaves the batch size at the engines' defaults: 8 for CTC, 16 for the Transformer.
WIDTH_PER_BATCH_LINE = 480
DEFAULT_BATCH_SIZE = 8
TRANSFORMER_BATCH_SIZE = 16
#: The page-parser [LINE_CROPPER] INTERP that matches our cropper best (docs/export.md).
RECOMMENDED_INTERP = 2
#: TransformerEngineLineOCR centres narrower inputs in this many columns and generates at most this many
#: tokens per line (the end token included).
TRANSFORMER_MIN_WIDTH = 1088
TRANSFORMER_MAX_STEPS = 210
TRANSFORMER_METHOD = "pytorch_ocr-transformer"  # the page parser's [OCR] METHOD for that engine
ENGINE_FILE = "ocr_engine.json"
CHECKPOINT_FILE = "model.pt"

#: Inference presets of `evaluate model` (docs/export.md): ``native`` runs the model as in validation
#: (whole lines, batch padding masked); ``pero-0.8.0`` uses the engine's input layout and its limits
#: (width cap, and for encoder–decoders 210 tokens per line); ``pero-unbounded`` the same layout without
#: them.
PRESETS = ("native", "pero-0.8.0", "pero-unbounded")


class ExportError(ValueError):
    pass


def max_input_width(batch_size: int = DEFAULT_BATCH_SIZE) -> int:
    """The engine's cap on its padded input width for a given engine batch size."""
    return WIDTH_PER_BATCH_LINE * batch_size


def engine_batch_size(recognizer: PeroEngineRecognizer | PeroTransformerEngineRecognizer) -> int:
    """The default batch size of the engine a recognizer emulates (it sets the width cap)."""
    return (
        TRANSFORMER_BATCH_SIZE
        if isinstance(recognizer, PeroTransformerEngineRecognizer)
        else DEFAULT_BATCH_SIZE
    )


def network_problems(config: Config) -> list[str]:
    """Reasons why the model of ``config`` cannot run in the engine's input layout (empty: it can)."""
    problems = []
    model = config.model
    if config.preprocessing.channel_order != "bgr":
        problems.append("preprocessing.channel_order must be bgr (the engine feeds BGR)")
    if model.type == "decoder_only":
        problems.append("decoder_only models have no PERO OCR engine (use the native bundle)")
        return problems
    if model.type == "encoder_decoder":
        if model.encoder.type not in ("transformer", "none"):
            problems.append(f"encoder {model.encoder.type}: the export supports transformer and none")
        return problems
    if model.encoder.type == "transformer":
        problems.append("encoder transformer: the CTC export supports multiscale_rnn and none")
    stride = 1
    for block in model.backbone.blocks:
        stride *= block.pool[1]
    if stride != SUBSAMPLING:
        problems.append(f"horizontal stride {stride}: the engine assumes {SUBSAMPLING}")
    if isinstance(model.encoder, EncoderConfig) and model.encoder.type == "multiscale_rnn":
        frames_multiple = 2 ** (model.encoder.scales - 1)
        if (WIDTH_MULTIPLE // SUBSAMPLING) % frames_multiple:
            problems.append(
                f"encoder scales {model.encoder.scales}: frame counts must be multiples of "
                f"{frames_multiple}, the engine guarantees multiples of {WIDTH_MULTIPLE // SUBSAMPLING}"
            )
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


def page_parser_settings(config: Config) -> dict[str, dict[str, Any]]:
    """The PERO page-parser settings a model needs, by section: ``[LINE_CROPPER]`` (PERO crops pages with
    its own cropper, configured there and not by ``ocr_engine.json``; docs/export.md) and, for
    encoder–decoders, the ``[OCR] METHOD`` that selects the Transformer engine."""
    sections: dict[str, dict[str, Any]] = {
        "LINE_CROPPER": {
            "LINE_HEIGHT": config.preprocessing.line_height,
            "LINE_SCALE": config.crop.vertical_scale,
            "INTERP": RECOMMENDED_INTERP,
        }
    }
    if config.model.type == "encoder_decoder":
        sections["OCR"] = {"METHOD": TRANSFORMER_METHOD}
    return sections


def export_pero_engine(
    directory: str | Path,
    config: Config,
    tokenizer: CharTokenizer,
    model: OcrModel,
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
    then keeps cuDNN's recurrent weight layout; ``checkpoint_scripted_on`` in ``ocr_engine.json``).
    Encoder–decoder engines need the page parser's ``[OCR] METHOD = pytorch_ocr-transformer``
    (``pero_training.page_parser`` in ``ocr_engine.json``)."""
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
        engine: dict[str, Any] = {
            "checkpoint": CHECKPOINT_FILE,
            "line_px_height": config.preprocessing.line_height,
            "line_vertical_scale": config.crop.vertical_scale,
            "net_name": f"pero_training.{config.model.type} ({pero_training.__version__})",
            "characters": list(tokenizer.vocabulary.symbols),
        }
        if config.model.type == "encoder_decoder":
            engine["exported"] = True  # TransformerEngineLineOCR loads TorchScript only with this flag
        write_json_atomic(
            root / ENGINE_FILE,
            {
                **engine,
                "pero_training": {
                    "version": pero_training.__version__,
                    "tested_pero_ocr": PERO_OCR_VERSION,
                    # cuda: model.pt keeps cuDNN's recurrent weight layout; cpu: it is the CPU file
                    "checkpoint_scripted_on": device,
                    "text": config.text.model_dump(mode="json"),
                    "cropper": config.crop.cropper,
                    "model_type": config.model.type,
                    **(
                        {"decoder_max_length": config.model.decoder.max_length}
                        if config.model.decoder is not None
                        else {}
                    ),
                    "page_parser": page_parser_settings(config),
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


def centred_input(x: torch.Tensor) -> torch.Tensor:
    """The Transformer engine's input: ``x`` centred in :data:`TRANSFORMER_MIN_WIDTH` columns of zeros if
    it is narrower (after the width cap)."""
    if x.shape[3] >= TRANSFORMER_MIN_WIDTH:
        return x
    start = (TRANSFORMER_MIN_WIDTH - x.shape[3]) // 2
    return nn.functional.pad(x, (start, TRANSFORMER_MIN_WIDTH - x.shape[3] - start))


def network_from_model(
    config: Config, model: OcrModel
) -> pero_network.PeroCtcNetwork | pero_network.PeroEncoderDecoderNetwork:
    """The engine network of a native model (eager, same weights, eval mode, on its device)."""
    problems = network_problems(config)
    if problems:
        raise ExportError("the model cannot run in the PERO engine layout: " + "; ".join(problems))
    network: pero_network.PeroCtcNetwork | pero_network.PeroEncoderDecoderNetwork
    if isinstance(model, CtcModel):
        network = pero_network.PeroCtcNetwork(config.model.model_dump(mode="json"), model.classes)
        network.load_state_dict(pero_network.network_state(model.state_dict()))
    else:
        network = pero_network.PeroEncoderDecoderNetwork(config.model.model_dump(mode="json"), model.classes)
        network.load_state_dict(pero_network.encoder_decoder_state(model.state_dict()))
    return network.to(next(model.parameters()).device).eval()


def engine_metadata(engine: str | Path) -> dict[str, Any]:
    """The ``pero_training`` section of an ``ocr_engine.json`` (empty for engines exported elsewhere)."""
    data = json.loads(Path(engine).read_text(encoding="utf-8"))
    return dict(data.get("pero_training") or {})


def _load_network(engine: str | Path, device: torch.device) -> tuple[Any, dict[str, Any]]:
    """The TorchScript network of an ``ocr_engine.json`` as the engines load it, and the JSON."""
    path = Path(engine)
    config = json.loads(path.read_text(encoding="utf-8"))
    if "embed_num" in config or "embed_id" in config:
        raise CheckpointError(f"{path}: engines with an embedding-ID input are not supported")
    checkpoint = Path(config["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = path.parent / checkpoint
    if device.type == "cpu":  # as the engines: on the CPU they load `<checkpoint>.cpu`
        checkpoint = Path(f"{checkpoint}.cpu")
    jit: Any = torch.jit  # untyped in torch < 2.16, absent from 2.16
    if not hasattr(jit, "load"):
        raise CheckpointError(
            f"torch {torch.__version__} cannot load TorchScript engines (removed in 2.16); "
            "run PERO OCR and score its transcripts with `evaluate predictions`"
        )
    return jit.load(str(checkpoint), map_location=device).eval(), config


def load_engine(
    engine: str | Path,
    device: str | torch.device = "cpu",
    max_width: int | None = None,
    max_steps: int = TRANSFORMER_MAX_STEPS,
) -> PeroEngineRecognizer | PeroTransformerEngineRecognizer:
    """The recognizer of an exported engine (needs a torch that loads TorchScript, i.e. < 2.16): a
    Transformer engine if the network has ``decode_step``, else a CTC engine called as ``model(x)``.
    Engines that need a writing-style embedding input (``embed_num``/``embed_id``) are not supported."""
    device = torch.device(device)
    network, config = _load_network(engine, device)
    characters, height = config["characters"], int(config["line_px_height"])
    if hasattr(network, "decode_step"):
        if not config.get("exported"):
            raise CheckpointError(f"{engine}: a Transformer engine must be exported (TorchScript)")
        recognizer = PeroTransformerEngineRecognizer(
            network, characters, height, device, max_width, max_steps
        )
        width = config.get("max_line_width")
        recognizer.max_line_width = int(width) if width is not None else None
        return recognizer
    return PeroEngineRecognizer(network, characters, height, device, max_width)


class PeroEngineRecognizer:
    """Runs a PERO OCR CTC network (an exported engine, :func:`load_engine`, or a native model's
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
        """The CTC engine of an ``ocr_engine.json`` (see :func:`load_engine`)."""
        recognizer = load_engine(engine, device, max_width)
        if not isinstance(recognizer, PeroEngineRecognizer):
            raise CheckpointError(f"{engine} is not a CTC engine")
        return recognizer

    def logits(self, batch: LineBatch) -> torch.Tensor:
        """Logits ``[N, C + 1, W']`` of the engine's input for ``batch`` (float images on the device)."""
        x = _capped(self, engine_input(batch.images.to(self.device), self.height), batch)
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


def _capped(
    recognizer: PeroEngineRecognizer | PeroTransformerEngineRecognizer, x: torch.Tensor, batch: LineBatch
) -> torch.Tensor:
    """``x`` cut to the recognizer's ``max_width`` (counting the lines that lose content)."""
    if recognizer.max_width is not None and x.shape[3] > recognizer.max_width:
        recognizer.truncated += int((batch.context_widths() + LINE_PADDING > recognizer.max_width).sum())
        return x[:, :, :, : recognizer.max_width]
    return x


class PeroTransformerEngineRecognizer:
    """Runs a network with the Transformer engine's interface (an exported engine, :func:`load_engine`,
    or a native model's :func:`network_from_model`) as that engine does: engine input layout, width cap
    ``max_width``, centring in 1088 columns, ``encode``/``adapt`` once and ``decode_step`` with the labels
    so far for at most ``max_steps`` steps (the engine's 210), greedy. Produced padding tokens are
    skipped. ``truncated`` counts lines cut by the width cap, ``unterminated`` lines without an end within
    ``max_steps``. Inference only."""

    def __init__(
        self,
        network: Any,
        characters: Sequence[str],
        height: int,
        device: str | torch.device = "cpu",
        max_width: int | None = None,
        max_steps: int = TRANSFORMER_MAX_STEPS,
    ) -> None:
        self.network = network
        self.characters = characters
        self.height = height
        self.device = torch.device(device)
        self.max_width = max_width
        self.max_steps = max_steps
        #: The engine's ``max_line_width`` (legacy engines): wider lines are split into overlapping parts
        #: by the engine, which this recognizer does not emulate; it always reads whole lines.
        self.max_line_width: int | None = None
        self.truncated = 0
        self.unterminated = 0

    def __call__(self, batch: LineBatch) -> Sequence[Prediction]:
        x = _capped(self, engine_input(batch.images.to(self.device), self.height), batch)
        x = centred_input(x)
        boundary, pad = len(self.characters), len(self.characters) + 1
        with torch.no_grad():
            encoded = self.network.adapt(self.network.encode(x))
            labels = torch.full((x.shape[0], 1), boundary, dtype=torch.int64, device=self.device)
            alive = torch.ones(x.shape[0], dtype=torch.bool, device=self.device)
            log_probability = torch.zeros(x.shape[0], dtype=torch.float64, device=self.device)
            produced = torch.zeros(x.shape[0], dtype=torch.int64, device=self.device)
            for _ in range(self.max_steps):
                logits = self.network.decode_step(encoded, labels).float()
                if logits.shape[-1] != len(self.characters) + 2:
                    raise ValueError(
                        f"the network has {logits.shape[-1]} classes for {len(self.characters)} characters"
                    )
                best, token = logits.log_softmax(dim=-1).max(dim=-1)
                log_probability += torch.where(alive, best.double(), 0.0)
                produced += alive.long()
                alive = alive & (token != boundary)
                labels = torch.cat([labels, token[:, None]], dim=1)
                if not bool(alive.any()):
                    break
        self.unterminated += int(alive.sum())
        predictions = []
        for row, steps, total in zip(
            labels[:, 1:].tolist(), produced.tolist(), log_probability.tolist(), strict=True
        ):
            text = []
            for token in row[:steps]:
                if token == boundary:
                    break
                if token != pad:
                    text.append(self.characters[token])
            confidence = float(torch.tensor(total / max(steps, 1)).exp())
            predictions.append(Prediction("".join(text), confidence))
        return predictions
