"""Model families by ``model.type``: construction, token layout and recognizer."""

from __future__ import annotations

import torch

from pero_training.config import ModelConfig
from pero_training.evaluation.evaluator import Recognizer
from pero_training.models.ctc import CtcModel, CtcRecognizer, build_ctc_model
from pero_training.models.decoder_only import (
    DecoderOnlyModel,
    DecoderOnlyRecognizer,
    build_decoder_only_model,
)
from pero_training.models.encoder_decoder import (
    EncoderDecoderModel,
    EncoderDecoderRecognizer,
    build_encoder_decoder_model,
)
from pero_training.text.tokenizer import CharTokenizer, LayoutKind

OcrModel = CtcModel | EncoderDecoderModel | DecoderOnlyModel


def layout_kind(config: ModelConfig) -> LayoutKind:
    """The token layout a model type needs."""
    return LayoutKind.CTC if config.type == "ctc" else LayoutKind.AUTOREGRESSIVE


def build_model(config: ModelConfig, tokenizer: CharTokenizer) -> OcrModel:
    if config.type == "ctc":
        return build_ctc_model(config, tokenizer)
    if config.type == "decoder_only":
        return build_decoder_only_model(config, tokenizer)
    return build_encoder_decoder_model(config, tokenizer)


def build_recognizer(
    model: OcrModel, tokenizer: CharTokenizer, dtype: torch.dtype | None = None
) -> Recognizer:
    """Native greedy recognition (validation and ``evaluate model --preset native``)."""
    if isinstance(model, CtcModel):
        return CtcRecognizer(model, tokenizer, dtype)
    if isinstance(model, DecoderOnlyModel):
        return DecoderOnlyRecognizer(model, tokenizer, dtype)
    return EncoderDecoderRecognizer(model, tokenizer, dtype)
