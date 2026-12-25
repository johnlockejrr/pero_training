"""Import of PERO OCR training weights of ``VGG_LSTM_B64_L17_S4_CB4`` CTC models.

The default model config reimplements this architecture; this module maps the parameter names of a
legacy training checkpoint (``checkpoint_*.pth``, a plain state dict) onto :class:`CtcModel`. It is
used to verify the reimplementation against exported PERO models and to start from existing weights.
"""

from __future__ import annotations

import re

import torch

from pero_training.config import ModelConfig
from pero_training.models.ctc import CtcModel

LEGACY_NET = "VGG_LSTM_B64_L17_S4_CB4"


def _legacy_layer_names(config: ModelConfig) -> dict[str, str]:
    """Legacy ``blocks_2d.blocks_2d`` layer paths → our ``backbone.layers`` indices (only layers with
    parameters). Legacy blocks: conv, act per convolution, then pool and dropout; the last block is a
    nested Sequential (conv, act, conv, act, pool) followed by batch normalization and dropout."""
    names: dict[str, str] = {}
    legacy, ours = 0, 0
    blocks = config.backbone.blocks
    for number, block in enumerate(blocks):
        last = number == len(blocks) - 1
        for conv in range(block.convs):
            source = f"{legacy}.{2 * conv}" if last else f"{legacy + 2 * conv}"
            names[source] = str(ours)
            ours += 2
        ours += 2  # pool, dropout
        legacy += 1 if last else 2 * block.convs + 2
    if config.backbone.batch_norm:
        names[str(legacy)] = str(ours)
    return names


def import_legacy_state_dict(model: CtcModel, state: dict[str, torch.Tensor]) -> None:
    """Load a legacy ``VGG_LSTM_B64_L17_S4_CB4`` state dict into ``model`` (strict: every parameter of
    both sides must be matched, with equal shapes)."""
    if model.config != ModelConfig():
        raise ValueError(f"legacy import supports only the default model config ({LEGACY_NET})")
    layers = _legacy_layer_names(model.config)
    mapped: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        match = re.fullmatch(r"blocks_2d\.blocks_2d\.(\d+(?:\.\d+)?)\.(\w+)", key)
        if match:
            if match.group(1) not in layers:
                raise ValueError(f"unexpected legacy parameter {key}")
            mapped[f"backbone.layers.{layers[match.group(1)]}.{match.group(2)}"] = value
        elif key.startswith("recurrent_block."):
            mapped["encoder." + key.removeprefix("recurrent_block.")] = value
        elif key.startswith("output_layer."):
            mapped["output." + key.removeprefix("output_layer.")] = value
        else:
            raise ValueError(f"unexpected legacy parameter {key}")
    model.load_state_dict(mapped, strict=True)
