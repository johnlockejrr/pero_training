"""Recognition models. See docs/models.md."""

from pero_training.models.checkpoint import (
    LoadedModel,
    initialize_encoder,
    load_checkpoint,
    save_checkpoint,
)
from pero_training.models.ctc import (
    CtcLoss,
    CtcModel,
    CtcOutput,
    CtcRecognizer,
    DecodedLine,
    build_ctc_model,
    ctc_loss,
    greedy_decode,
    token_spans,
)
from pero_training.models.decoder_only import (
    DecoderOnlyModel,
    DecoderOnlyRecognizer,
    build_decoder_only_model,
)
from pero_training.models.encoder_decoder import (
    DecoderOutput,
    EncoderDecoderModel,
    EncoderDecoderRecognizer,
    GeneratedLine,
    SequenceLoss,
    build_encoder_decoder_model,
    greedy_generate,
    sequence_loss,
    teacher_forcing,
)
from pero_training.models.factory import OcrModel, build_model, build_recognizer, layout_kind

__all__ = [
    "CtcLoss",
    "CtcModel",
    "CtcOutput",
    "CtcRecognizer",
    "DecodedLine",
    "DecoderOnlyModel",
    "DecoderOnlyRecognizer",
    "DecoderOutput",
    "EncoderDecoderModel",
    "EncoderDecoderRecognizer",
    "GeneratedLine",
    "LoadedModel",
    "OcrModel",
    "SequenceLoss",
    "build_ctc_model",
    "build_decoder_only_model",
    "build_encoder_decoder_model",
    "build_model",
    "build_recognizer",
    "ctc_loss",
    "greedy_decode",
    "greedy_generate",
    "initialize_encoder",
    "layout_kind",
    "load_checkpoint",
    "save_checkpoint",
    "sequence_loss",
    "teacher_forcing",
    "token_spans",
]
