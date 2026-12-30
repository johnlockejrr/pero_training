"""Fine-tuning of a starting model: frozen parameters, learning-rate factors and vocabulary extension.

* **Freezing** (:func:`freeze`): parameters selected by name prefix get ``requires_grad=False``; the
  optimizer never sees them. BatchNorm layers with frozen parameters stay in evaluation mode during
  training (:func:`train_mode`), so their running statistics are kept too.
* **Learning-rate factors** (:func:`parameter_groups`): AdamW groups per factor and weight decay.
* **Vocabulary extension** (:func:`extend_vocabulary`): a new model with more symbols is built and every
  parameter of the old one copied. Tables over the token layout (output layers, decoder embedding) are
  copied row by row with an exact map: text tokens keep their IDs, special tokens move behind the new
  symbols (both layouts put them after the text tokens). Rows of new symbols keep their fresh
  initialization. Only appending is supported: a vocabulary that drops or reorders symbols is an error.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

from pero_training.config import ModelConfig
from pero_training.text.tokenizer import CharTokenizer


class FinetuneError(ValueError):
    pass


def _matches(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def check_prefixes(model: nn.Module, prefixes: Iterable[str], setting: str) -> None:
    """Every prefix must select at least one parameter (typos must not be ignored)."""
    names = [name for name, _ in model.named_parameters()]
    unknown = [p for p in prefixes if not any(_matches(name, p) for name in names)]
    if unknown:
        components = sorted({name.split(".")[0] for name in names})
        raise FinetuneError(
            f"{setting}: no parameter is named {unknown} or below it; the model has {components} (see "
            "docs/training.md#fine-tuning)"
        )


def freeze(model: nn.Module, prefixes: Sequence[str]) -> int:
    """Disable gradients of the parameters under ``prefixes``; returns how many values were frozen."""
    check_prefixes(model, prefixes, "training.finetune.freeze")
    frozen = 0
    for name, parameter in model.named_parameters():
        if any(_matches(name, p) for p in prefixes):
            parameter.requires_grad_(False)
            frozen += parameter.numel()
    return frozen


def train_mode(model: nn.Module) -> None:
    """``model.train()``, except BatchNorm layers whose parameters are all frozen: they stay in eval mode, so
    their running statistics are kept too."""
    model.train()
    for module in model.modules():
        parameters = list(module.parameters())
        if (
            isinstance(module, nn.modules.batchnorm._BatchNorm)
            and parameters
            and not any(p.requires_grad for p in parameters)
        ):
            module.eval()


def parameter_groups(
    model: nn.Module, weight_decay: float, lr_scale: Mapping[str, float]
) -> list[dict[str, Any]]:
    """AdamW groups of the trainable parameters: weight decay for weight matrices and kernels only (not for
    biases and normalization), and ``lr_scale`` (key in each group) by the longest matching prefix. Groups are
    ordered deterministically (resume restores optimizer state by position)."""
    check_prefixes(model, lr_scale, "training.finetune.lr_scale")
    groups: dict[tuple[float, bool], list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        matching = [p for p in lr_scale if _matches(name, p)]
        scale = lr_scale[max(matching, key=len)] if matching else 1.0
        groups.setdefault((scale, parameter.ndim >= 2), []).append(parameter)
    return [
        {"params": params, "weight_decay": weight_decay if decay else 0.0, "lr_scale": scale}
        for (scale, decay), params in sorted(groups.items(), key=lambda item: (-item[0][0], not item[0][1]))
    ]


def extended_symbols(old: CharTokenizer, wanted: Iterable[str]) -> list[str]:
    """The symbols of ``wanted`` missing from ``old``, in their order."""
    present = set(old.vocabulary.symbols)
    added: list[str] = []
    for symbol in wanted:
        if symbol not in present and symbol not in added:
            added.append(symbol)
    return added


def extend_vocabulary(
    model: nn.Module, config: ModelConfig, old: CharTokenizer, new: CharTokenizer
) -> tuple[nn.Module, list[str]]:
    """A model for tokenizer ``new`` (whose vocabulary starts with ``old``'s) with all weights of ``model``;
    returns it and the names of the resized parameters."""
    from pero_training.models.factory import build_model

    old_symbols, new_symbols = old.vocabulary.symbols, new.vocabulary.symbols
    if new_symbols[: len(old_symbols)] != old_symbols:
        raise FinetuneError("the new vocabulary must start with all symbols of the model, in their order")
    if old.layout.kind is not new.layout.kind:
        raise FinetuneError(f"token layouts differ: {old.layout.kind} vs {new.layout.kind}")
    resized = build_model(config, new)
    old_text, new_text = old.layout.num_text, new.layout.num_text
    state = resized.state_dict()
    names = []
    with torch.no_grad():
        for name, value in model.state_dict().items():
            target = state[name]
            if target.shape == value.shape:
                target.copy_(value)
                continue
            rows = value.shape[0]
            if target.shape[1:] != value.shape[1:] or target.shape[0] - rows != new_text - old_text:
                raise FinetuneError(
                    f"cannot map parameter {name}: {tuple(value.shape)} to {tuple(target.shape)}"
                )
            mapping = torch.tensor([i if i < old_text else new_text + i - old_text for i in range(rows)])
            target.index_copy_(0, mapping, value.to(target.dtype))
            names.append(name)
    resized.load_state_dict(state)
    return resized, names


def trainable_counts(model: nn.Module) -> dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "frozen": total - trainable, "total": total}
