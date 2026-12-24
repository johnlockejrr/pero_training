"""Model checkpoints: the resolved config, the tokenizer and the model weights in one file.

A checkpoint is a ``torch.save`` dict of plain data and tensors, loaded with ``weights_only=True`` (no
code is unpickled). Training state (optimizer, step) may be added under ``training`` by the trainer.
The self-contained inference bundle for export is a separate format (#9).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from pero_training.config import Config, ConfigError, config_from_dict
from pero_training.models.ctc import CtcModel, build_ctc_model
from pero_training.text.tokenizer import CharTokenizer, TokenizationError

CHECKPOINT_FORMAT = "pero_training.checkpoint"
CHECKPOINT_FORMAT_VERSION = 1


class CheckpointError(ValueError):
    pass


@dataclass
class LoadedModel:
    config: Config
    tokenizer: CharTokenizer
    model: CtcModel
    training: dict[str, Any] | None = None


def save_checkpoint(
    path: str | Path,
    config: Config,
    tokenizer: CharTokenizer,
    model: CtcModel,
    training: dict[str, Any] | None = None,
) -> None:
    """Write a checkpoint atomically (temporary file, then rename)."""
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
    model = build_ctc_model(config.model, tokenizer)
    model.load_state_dict(data["model"])
    return LoadedModel(config, tokenizer, model.to(map_location), data.get("training"))
