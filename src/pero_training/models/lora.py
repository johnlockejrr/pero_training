"""LoRA adapters (low-rank updates of linear layers) for fine-tuning, and their merging.

:func:`apply_lora` replaces the selected :class:`torch.nn.Linear` modules of a model by
:class:`LoRALinear`: the original weight ``W`` (frozen) plus ``scale * B @ A`` with trainable ``A``
``[rank, in]`` (Kaiming-uniform) and ``B`` ``[out, rank]`` (zeros, so training starts from the original
model) and ``scale = alpha / rank``. Modules are selected by glob patterns over their names
(:func:`fnmatch.fnmatchcase`), e.g. ``encoder.core.layers.*`` or ``decoder.layers.*.feed_forward.*``.

Merging (:func:`merged_state_dict`) gives the ordinary state dict of the model with ``W + scale * B @ A``:
checkpoints store it as the model, so evaluation, bundles and PERO export need nothing special. Training
checkpoints also store the adapters and the original weights (:func:`lora_state`), so that a resumed run
continues exactly; an adapter file stores only the adapters with the fingerprint of the
base model they belong to (:func:`state_fingerprint`; ``pero-training model adapter``).
"""

from __future__ import annotations

import fnmatch
import hashlib
import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn

ADAPTER_FORMAT = "pero_training.lora_adapter"
ADAPTER_FORMAT_VERSION = 1


class LoraError(ValueError):
    pass


class LoRALinear(nn.Linear):
    """A linear layer with a low-rank update; ``weight`` and ``bias`` are the original (frozen) ones."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__(
            base.in_features, base.out_features, base.bias is not None, base.weight.device, base.weight.dtype
        )
        with torch.no_grad():
            self.weight.copy_(base.weight)
            if base.bias is not None:
                self.bias.copy_(base.bias)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(base.bias.requires_grad if base.bias is not None else False)
        self.rank, self.scale = rank, alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = nn.functional.linear(nn.functional.linear(self.lora_dropout(x), self.lora_a), self.lora_b)
        return super().forward(x) + self.scale * update

    def merged_weight(self) -> torch.Tensor:
        return self.weight + self.scale * (self.lora_b @ self.lora_a).to(self.weight.dtype)


def apply_lora(
    model: nn.Module, targets: Sequence[str], rank: int, alpha: float, dropout: float
) -> list[str]:
    """Replace the linear modules whose names match ``targets`` by :class:`LoRALinear`; returns their names.
    A pattern that matches no linear module is an error."""
    linear = [name for name, module in model.named_modules() if type(module) is nn.Linear]
    chosen = [name for name in linear if any(fnmatch.fnmatchcase(name, pattern) for pattern in targets)]
    unmatched = [p for p in targets if not any(fnmatch.fnmatchcase(name, p) for name in linear)]
    if unmatched:
        examples = ", ".join(linear[:6])
        raise LoraError(f"training.finetune.lora.targets {unmatched} match no linear layer (e.g. {examples})")
    for name in chosen:
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attribute, LoRALinear(getattr(parent, attribute), rank, alpha, dropout))
    return chosen


def lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}


def merged_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """The state dict of the model without adapters: merged weights, no ``lora_*`` entries."""
    state = {k: v for k, v in model.state_dict().items() if not k.rsplit(".", 1)[-1].startswith("lora_")}
    with torch.no_grad():
        for name, module in lora_modules(model).items():
            state[f"{name}.weight"] = module.merged_weight().detach()
    return state


def lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """The adapters (``<module>.lora_a``, ``.lora_b``) and the original weights (``<module>.weight``)."""
    state: dict[str, torch.Tensor] = {}
    for name, module in lora_modules(model).items():
        state[f"{name}.lora_a"] = module.lora_a.detach().cpu()
        state[f"{name}.lora_b"] = module.lora_b.detach().cpu()
        state[f"{name}.weight"] = module.weight.detach().cpu()
    return state


def load_lora_state(model: nn.Module, state: Mapping[str, torch.Tensor], adapters_only: bool = False) -> None:
    """Load :func:`lora_state` (or only the adapters) into a model with the same adapters."""
    modules = lora_modules(model)
    expected = {
        f"{n}.{p}"
        for n in modules
        for p in (("lora_a", "lora_b") if adapters_only else ("lora_a", "lora_b", "weight"))
    }
    if set(state) != expected:
        raise LoraError(
            f"adapter state does not match the model's adapters ({len(state)} vs {len(expected)} tensors)"
        )
    with torch.no_grad():
        for key, value in state.items():
            name, _, parameter = key.rpartition(".")
            getattr(modules[name], parameter).copy_(value)


def state_fingerprint(state: Mapping[str, torch.Tensor]) -> str:
    """Identifies model weights (names, shapes, dtypes and values)."""
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        digest.update(f"{key}\0{tuple(value.shape)}\0{value.dtype}\0".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes() if value.numel() else b"")
    return digest.hexdigest()[:16]
