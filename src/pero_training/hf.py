"""Hugging Face Transformers packaging (optional extra ``hf``: ``uv sync --extra hf`` in a checkout, or
``pip install "pero-training[hf] @ git+https://github.com/michal-hradis/pero_training"``).

A model saved by :func:`save_pretrained` is an ordinary Transformers directory: ``config.json``
(:class:`PeroOcrConfig`, model type ``pero_ocr``) and ``model.safetensors``. Importing this module registers
the classes with the Auto API, so no remote code is ever loaded::

    import pero_training.hf  # registers model type "pero_ocr"
    from transformers import AutoModel

    model = AutoModel.from_pretrained("path/or/hub-id")  # PeroOcrModel
    processor = PeroOcrProcessor.from_pretrained("path/or/hub-id")
    inputs = processor(images)  # line crops: RGB uint8 arrays or PIL images
    texts = processor.batch_decode(model.transcribe(**inputs))

* :class:`PeroOcrConfig` holds the native inference sections (``model``, ``preprocessing``, ``text``,
  ``crop``) and the tokenizer, exactly as a native bundle does (`pero_training.models.bundle`).
* :class:`PeroOcrModel` wraps the native network (any ``model.type``) as ``self.ocr``: ``forward`` returns the
  native outputs' logits, :meth:`PeroOcrModel.transcribe` decodes greedily with the native recognizer.
* :class:`PeroOcrProcessor` turns line crops into model inputs with the same code as training and
  evaluation (`pero_training.data.batching.LineCollator`), and token IDs back into text.

Results equal the native model's (tested). PERO OCR exports stay independent of this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.utils import ModelOutput  # type: ignore[attr-defined]

from pero_training.config import Config, config_from_dict
from pero_training.contracts import LineBatch, LineRecord
from pero_training.data.batching import LineCollator
from pero_training.models.bundle import INFERENCE_SECTIONS
from pero_training.models.checkpoint import check_consistency
from pero_training.models.ctc import greedy_decode
from pero_training.models.decoder_only import DecoderOnlyModel
from pero_training.models.encoder_decoder import EncoderDecoderModel, GeneratedLine, greedy_generate
from pero_training.models.factory import OcrModel, build_model
from pero_training.text.tokenizer import CharTokenizer

MODEL_TYPE = "pero_ocr"


class PeroOcrConfig(PretrainedConfig):
    """``pero_training``: the inference config sections; ``tokenizer``: `CharTokenizer.to_dict`."""

    model_type = MODEL_TYPE

    def __init__(
        self,
        pero_training: dict[str, Any] | None = None,
        tokenizer: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.pero_training = pero_training or {}
        self.tokenizer = tokenizer or {}
        super().__init__(**kwargs)

    @classmethod
    def from_native(cls, config: Config, tokenizer: CharTokenizer) -> PeroOcrConfig:
        data = config.model_dump(mode="json")
        return cls({section: data[section] for section in INFERENCE_SECTIONS}, tokenizer.to_dict())

    def native(self) -> tuple[Config, CharTokenizer]:
        """The native config (inference sections, defaults elsewhere) and tokenizer."""
        config = config_from_dict(dict(self.pero_training), origin="Hugging Face config (pero_training)")
        return config, CharTokenizer.from_dict(self.tokenizer)


@dataclass
class PeroOcrOutput(ModelOutput):
    """``logits``: CTC frame logits ``[B, T, classes]`` or teacher-forced token logits ``[B, L, classes]``;
    ``lengths``: valid frames (CTC) or visual tokens (autoregressive models) per line."""

    logits: torch.Tensor | None = None
    lengths: torch.Tensor | None = None


class PeroOcrModel(PreTrainedModel):
    config_class = PeroOcrConfig
    base_model_prefix = "ocr"
    main_input_name = "pixel_values"

    def __init__(self, config: PeroOcrConfig) -> None:
        super().__init__(config)
        native, tokenizer = config.native()
        self.ocr: OcrModel = build_model(native.model, tokenizer)
        check_consistency(native, tokenizer, self.ocr)
        self.post_init()

    def _init_weights(self, module: torch.nn.Module) -> None:
        """Weights come from the native model; nothing to initialize here."""

    def forward(
        self,
        pixel_values: torch.Tensor,
        widths: torch.Tensor,
        decoder_input_ids: torch.Tensor | None = None,
    ) -> PeroOcrOutput:
        """``pixel_values`` ``[B, 3, H, W]`` in [0, 1] and the line ``widths`` ``[B]`` (from the processor);
        autoregressive models also take ``decoder_input_ids`` (boundary token, then text)."""
        if isinstance(self.ocr, EncoderDecoderModel | DecoderOnlyModel):
            if decoder_input_ids is None:
                raise ValueError("autoregressive models need decoder_input_ids (or use transcribe)")
            output = self.ocr(pixel_values, widths, decoder_input_ids)
            return PeroOcrOutput(output.logits, output.memory_lengths)
        frames = self.ocr(pixel_values, widths)
        return PeroOcrOutput(frames.logits, frames.lengths)

    @torch.no_grad()
    def transcribe(
        self, pixel_values: torch.Tensor, widths: torch.Tensor, max_length: int | None = None
    ) -> list[GeneratedLine]:
        """Greedy recognition (eval mode): text token IDs and confidences per line, as the native
        recognizers produce them (CTC: best path; autoregressive: up to ``max_length`` tokens)."""
        self.eval()
        device = self.device
        pixel_values, widths = pixel_values.to(device), widths.to(device)
        model = self.ocr
        if isinstance(model, DecoderOnlyModel | EncoderDecoderModel):
            assert model.config.decoder is not None
            limit = max_length or model.config.decoder.max_length
            memory = model.encode(pixel_values, widths)
            if isinstance(model, DecoderOnlyModel):
                return model.generate(memory, limit)
            return greedy_generate(model.decode, memory, model.boundary, model.pad, limit)
        return [
            GeneratedLine(line.ids, line.confidence, True)
            for line in greedy_decode(model(pixel_values, widths))
        ]


class PeroOcrProcessor:
    """Line crops → model inputs, token IDs → text. ``images``: ``[H, W, 3]`` uint8 arrays in RGB (or
    ``bgr=True``) or PIL images; each is resized to the model's line height keeping its aspect ratio."""

    def __init__(self, config: Config, tokenizer: CharTokenizer) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.collator = LineCollator(config.preprocessing.line_height, config.preprocessing.channel_order)

    @classmethod
    def from_pretrained(cls, path: str | Path, **kwargs: Any) -> PeroOcrProcessor:
        config = PeroOcrConfig.from_pretrained(path, **kwargs)
        return cls(*config.native())

    def batch(self, images: Sequence[Any], bgr: bool = False) -> LineBatch:
        records = []
        for number, image in enumerate(images):
            array = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image, dtype=np.uint8)
            if array.ndim != 3 or array.shape[2] != 3:
                raise ValueError(f"image {number}: expected [height, width, 3], got {array.shape}")
            bgr_image = array if bgr else array[..., ::-1]
            records.append(LineRecord(f"line{number}", np.ascontiguousarray(bgr_image), ""))
        return self.collator(records)

    def __call__(self, images: Sequence[Any], bgr: bool = False) -> dict[str, torch.Tensor]:
        batch = self.batch(images, bgr)
        return {"pixel_values": batch.images.float() / 255.0, "widths": batch.context_widths()}

    def batch_decode(self, lines: Sequence[GeneratedLine | Sequence[int]]) -> list[str]:
        return [
            self.tokenizer.decode(line.ids if isinstance(line, GeneratedLine) else tuple(line))
            for line in lines
        ]


def save_pretrained(directory: str | Path, config: Config, tokenizer: CharTokenizer, model: OcrModel) -> Path:
    """Write ``model`` as a Transformers directory (``config.json``, ``model.safetensors``)."""
    check_consistency(config, tokenizer, model)
    wrapper = PeroOcrModel(PeroOcrConfig.from_native(config, tokenizer))
    wrapper.ocr.load_state_dict(model.state_dict())
    wrapper.save_pretrained(str(directory))
    return Path(directory)


AutoConfig.register(MODEL_TYPE, PeroOcrConfig, exist_ok=True)
AutoModel.register(PeroOcrConfig, PeroOcrModel, exist_ok=True)
