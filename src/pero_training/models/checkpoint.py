"""Model checkpoints: the resolved config, the tokenizer and the model weights in one file.

A checkpoint is a ``torch.save`` dict of plain data and tensors, loaded with ``weights_only=True`` (no
code is unpickled). Training state (optimizer, step) may be added under ``training`` by the trainer.
The self-contained inference bundle for export is a separate format (docs/export.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from pero_training.config import Config, ConfigError, config_from_dict
from pero_training.models.factory import OcrModel, build_model, layout_kind
from pero_training.text.tokenizer import CharTokenizer, TokenizationError

CHECKPOINT_FORMAT = "pero_training.checkpoint"
CHECKPOINT_FORMAT_VERSION = 1


class CheckpointError(ValueError):
    pass


@dataclass
class LoadedModel:
    config: Config
    tokenizer: CharTokenizer
    model: OcrModel
    training: dict[str, Any] | None = None


def save_checkpoint(
    path: str | Path,
    config: Config,
    tokenizer: CharTokenizer,
    model: OcrModel,
    training: dict[str, Any] | None = None,
) -> None:
    """Write a checkpoint atomically (temporary file, then rename). The tokenizer must match the text
    config (normalization, unknown-symbol handling) and the model's class count."""
    check_consistency(config, tokenizer, model)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "config": config.model_dump(mode="json"),
        "tokenizer": tokenizer.to_dict(),
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    if training is not None:
        data["training"] = training
    temporary = target.with_name(target.name + ".tmp")
    torch.save(data, temporary)
    temporary.replace(target)


def check_consistency(config: Config, tokenizer: CharTokenizer, model: OcrModel) -> None:
    """Raise CheckpointError if the tokenizer contradicts ``config.text`` or the model, or the model was
    built from another model config: a checkpoint must describe exactly what it contains."""
    text = config.text
    stored = (str(tokenizer.normalization), str(tokenizer.unknown), tokenizer.unknown_symbol)
    expected = (text.normalization, text.unknown, text.unknown_symbol)
    if stored != expected:
        raise CheckpointError(
            f"tokenizer (normalization, unknown, unknown_symbol) = {stored} contradicts the text config "
            f"{expected}"
        )
    if tokenizer.layout.kind != layout_kind(config.model):
        raise CheckpointError(
            f"a {config.model.type} model needs the {layout_kind(config.model)} token layout, the tokenizer "
            f"has {tokenizer.layout.kind}"
        )
    if tokenizer.layout.size != model.classes:
        raise CheckpointError(f"tokenizer has {tokenizer.layout.size} classes, the model {model.classes}")
    if model.config != config.model:
        raise CheckpointError("the model was built from a different model config than the one saved")


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> LoadedModel:
    """Rebuild the model of a checkpoint from its config and tokenizer and load its weights."""
    try:
        data = torch.load(Path(path), map_location=map_location, weights_only=True)
    except (OSError, RuntimeError) as error:
        raise CheckpointError(f"cannot read checkpoint {path}: {error}") from None
    if not isinstance(data, dict) or data.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path} is not a pero_training checkpoint")
    if data.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(
            f"{path}: checkpoint format version {data.get('format_version')} is not supported "
            f"(expected {CHECKPOINT_FORMAT_VERSION})"
        )
    try:
        config = config_from_dict(data["config"], origin=f"{path} (stored config)")
        tokenizer = CharTokenizer.from_dict(data["tokenizer"])
    except (ConfigError, TokenizationError, KeyError) as error:
        raise CheckpointError(f"{path}: {error}") from None
    model = build_model(config.model, tokenizer)
    try:
        check_consistency(config, tokenizer, model)
    except CheckpointError as error:
        raise CheckpointError(f"{path}: {error}") from None
    model.load_state_dict(data["model"])
    return LoadedModel(config, tokenizer, model.to(map_location), data.get("training"))
