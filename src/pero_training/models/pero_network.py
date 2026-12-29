"""PERO OCR inference networks of inference bundles; standalone: imports only torch and the standard
library (and :mod:`pero_training.models.attention`, loaded from its file when run as a script).

TorchScript, the format PERO OCR loads, was removed from PyTorch in 2.16, while pero-ocr 0.8.0 itself
requires ``torch<2.14``. This module can therefore also be run as a script by the Python of another
environment (typically the pero-ocr one) to write the TorchScript file with that environment's torch::

    python -I pero_network.py BUNDLE_DIRECTORY OUTPUT.pt

It writes ``OUTPUT.pt.cpu`` (CPU) and ``OUTPUT.pt``. The latter is scripted on a CUDA device when one is
available: there the recurrent weights are flattened into cuDNN's buffer layout, and the file keeps
that layout, so the engine does not repack the weights on every call. Without a GPU, ``OUTPUT.pt`` is
the CPU file (correct, but slower on GPUs). The last line printed is ``gpu`` or ``cpu``.

It rebuilds the network from ``bundle.json`` and ``model.safetensors`` (read without the safetensors
package):

* CTC bundles: :class:`PeroCtcNetwork`, called as ``model(x)``. It processes the full input width without
  masking, which is what the native :class:`~pero_training.models.ctc.CtcModel` computes for one line
  that fills its batch.
* Encoder–decoder bundles: :class:`PeroEncoderDecoderNetwork`, with the ``encode`` / ``adapt`` /
  ``decode_step`` methods of PERO's Transformer engine. ``encode`` first removes the zero columns the
  engine puts around each line (:func:`content_columns`), then runs the native backbone (with its
  masking), encoder and decoder code on the line alone, so the engine computes what native inference
  computes for that line, provided the crop's first and last columns are not entirely black.

The parity with the native models is tested (tests/test_export.py). See docs/export.md.
"""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import torch
from torch import nn


def _attention_module() -> ModuleType:
    if __package__:
        from pero_training.models import attention

        return attention
    # Run as a script by another environment's Python, without pero_training: load the sibling file.
    name = "pero_training_attention"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("attention.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


attention = _attention_module()


def _jit_export[F: Callable[..., Any]](function: F) -> F:
    """``torch.jit.export`` (methods TorchScript compiles besides ``forward``); absent from torch 2.16."""
    export = getattr(getattr(torch, "jit", None), "export", None)
    return cast(F, export(function)) if export is not None else function


_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def read_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    """The tensors of a safetensors file (little-endian header length, JSON header, raw data)."""
    data = Path(path).read_bytes()
    (size,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + size])
    header.pop("__metadata__", None)
    body = memoryview(data)[8 + size :]
    tensors = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        raw = bytearray(body[start:end])
        dtype = _DTYPES[entry["dtype"]]
        tensor = torch.frombuffer(raw, dtype=dtype) if raw else torch.empty(0, dtype=dtype)
        tensors[name] = tensor.reshape(entry["shape"]).clone()
    return tensors


def _vgg_layers(backbone: dict[str, Any]) -> tuple[nn.Sequential, int]:
    """The layers of :class:`~pero_training.models.backbone.VggBackbone` (equal state dict indices)."""
    layers: list[nn.Module] = []
    channels = 3
    for block in backbone["blocks"]:
        for _ in range(block["convs"]):
            layers.append(nn.Conv2d(channels, block["channels"], 3, padding=1))
            layers.append(nn.ReLU() if block.get("activation", "relu") == "relu" else nn.LeakyReLU())
            channels = block["channels"]
        layers.append(nn.MaxPool2d(tuple(block["pool"]), tuple(block["pool"])))
        layers.append(nn.Dropout(0.0))
    if backbone["batch_norm"]:
        layers.append(nn.BatchNorm2d(channels))
    return nn.Sequential(*layers), channels


class PeroCtcNetwork(nn.Module):
    """``[N, 3, H, W]`` (float, BGR, 0–1) → logits ``[N, classes, W / stride]`` for a CTC ``model``
    config section. Valid for widths whose frame count is a multiple of ``2^(scales - 1)``."""

    def __init__(self, model: dict[str, Any], classes: int) -> None:
        super().__init__()
        backbone, encoder = model["backbone"], model["encoder"]
        self.blocks_2d, channels = _vgg_layers(backbone)
        self.multiscale = encoder["type"] == "multiscale_rnn"
        cell = nn.LSTM if encoder.get("cell", "lstm") == "lstm" else nn.GRU
        hidden = int(encoder["hidden"])
        scales = int(encoder["scales"]) if self.multiscale else 0
        final = int(encoder["final_layers"]) if self.multiscale else 0
        self.scales = nn.ModuleList(
            [
                cell(
                    channels, hidden, num_layers=int(encoder["layers"]), bidirectional=True, batch_first=True
                )
                for _ in range(scales)
            ]
        )
        self.final = nn.ModuleList(
            [cell(2 * hidden, hidden, num_layers=final, bidirectional=True, batch_first=True)]
            if final
            else []
        )
        self.hidden = 2 * hidden
        features = self.hidden if self.multiscale else channels
        kernel = int(model["output_kernel"])
        self.output_layer = nn.Conv1d(features, classes, kernel, padding=kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.blocks_2d(x).amax(dim=2).transpose(1, 2)  # [N, T, D]
        if self.multiscale:
            result = torch.zeros(
                features.shape[0],
                features.shape[1],
                self.hidden,
                dtype=features.dtype,
                device=features.device,
            )
            scaled = features
            factor = 1
            for number, layer in enumerate(self.scales):
                if number > 0:
                    scaled = nn.functional.max_pool1d(scaled.transpose(1, 2), 2).transpose(1, 2)
                    factor = factor * 2
                output, _ = layer(scaled)
                result = result + output.repeat_interleave(factor, dim=1)
            for layer in self.final:
                result, _ = layer(result)
            features = result
        logits: torch.Tensor = self.output_layer(features.transpose(1, 2))
        return logits


def _masked(x: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
    columns = torch.arange(x.shape[3], device=x.device)
    return x * (columns[None, :] < widths[:, None]).to(x.dtype)[:, None, None, :]


class MaskedVgg(nn.Module):
    """The native backbone (:class:`~pero_training.models.backbone.VggBackbone`) in TorchScript form:
    ``[N, 3, H, W]`` with context ``widths`` ``[N]`` → features ``[N, T, D]`` and context lengths
    ``[N]``, masking every sample beyond its width after each convolution."""

    def __init__(self, backbone: dict[str, Any]) -> None:
        super().__init__()
        self.layers, self.output_size = _vgg_layers(backbone)
        self.kinds: list[int] = []  # 1: convolution, 2: max pooling, 0: other
        self.column_pools: list[int] = []
        for layer in self.layers:
            self.kinds.append(
                1 if isinstance(layer, nn.Conv2d) else 2 if isinstance(layer, nn.MaxPool2d) else 0
            )
            pool = layer.kernel_size if isinstance(layer, nn.MaxPool2d) else 1
            self.column_pools.append(int(pool[1]) if isinstance(pool, tuple) else int(pool))
        self.stride = math.prod(int(block["pool"][1]) for block in backbone["blocks"])

    def forward(self, x: torch.Tensor, widths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        width = max((x.shape[3] + self.stride - 1) // self.stride, 1) * self.stride
        x = nn.functional.pad(x, (0, width - x.shape[3]))
        x = _masked(x, widths)
        scaled = widths
        for number, layer in enumerate(self.layers):
            x = layer(x)
            if self.kinds[number] == 2:
                pool = self.column_pools[number]
                scaled = torch.div(scaled + pool - 1, pool, rounding_mode="floor")
            elif self.kinds[number] == 1:
                x = _masked(x, scaled)
        features = x.amax(dim=2).transpose(1, 2)
        offset = self.stride / 2
        lengths = torch.ceil((widths.to(torch.float64) - offset) / self.stride).clamp(min=0)
        return features, lengths.to(torch.int64).clamp(max=features.shape[1])


class _Passthrough(nn.Module):
    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return features


def content_columns(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each sample of ``x`` ``[N, C, H, W]`` shifted left so that its first column with a nonzero value
    comes first, zero beyond its last such column, and the widths of these column ranges ``[N]``."""
    nonzero = (x != 0).any(dim=1).any(dim=1)  # [N, W]
    columns = torch.arange(x.shape[3], device=x.device)
    first = torch.where(nonzero, columns, x.shape[3]).amin(dim=1)
    last = torch.where(nonzero, columns, -1).amax(dim=1)
    widths = (last + 1 - first).clamp(min=0)
    index = (first[:, None] + columns[None, :]).clamp(max=x.shape[3] - 1)
    shifted = x.gather(3, index[:, None, None, :].expand(x.shape))
    return _masked(shifted, widths), widths


class PeroEncoderDecoderNetwork(nn.Module):
    """An encoder–decoder ``model`` config section with the interface of PERO's Transformer engine:

    * ``encode(x)``: ``[N, 3, H, W]`` (float, BGR, 0–1, lines surrounded by zero columns) → ``[T, N, D + 1]``,
      the decoder memory with each token's validity (1 or 0) as the last feature.
    * ``adapt(encoded)``: the identity.
    * ``decode_step(encoded, labels)``: ``labels`` ``[N, L]`` (boundary first) → logits ``[N, classes]``
      of the next token; padding gets ``-inf``. A line without visual tokens (e.g. narrower than half the
      stride, or all black) gets only the boundary, so it ends at once with no text, as natively.

    Widths are recovered from the nonzero columns, so all-black columns at the start or end of a crop are
    removed: the engine's result equals native inference for crops whose first and last columns are not
    entirely black (zero in every channel and row).
    """

    def __init__(self, model: dict[str, Any], classes: int) -> None:
        super().__init__()
        self.backbone = MaskedVgg(model["backbone"])
        encoder, decoder = model["encoder"], model["decoder"]
        self.encoder: nn.Module = _Passthrough()
        memory_size = self.backbone.output_size
        if encoder["type"] == "transformer":
            args = (encoder["dim"], encoder["heads"], encoder["layers"], encoder["ff"], 0.0)
            self.encoder = attention.TransformerEncoder(memory_size, *args)
            memory_size = int(encoder["dim"])
        elif encoder["type"] != "none":
            raise ValueError(f"encoder {encoder['type']!r} is not supported in the PERO export")
        self.decoder = attention.TransformerDecoder(
            classes, memory_size, decoder["dim"], decoder["heads"], decoder["layers"], decoder["ff"], 0.0
        )
        self.pad = classes - 1

    @_jit_export
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x, widths = content_columns(x)
        features, lengths = self.backbone(x, widths)
        memory: torch.Tensor = self.encoder(features, lengths)
        positions = torch.arange(memory.shape[1], device=memory.device)
        valid = (positions[None, :] < lengths[:, None]).to(memory.dtype)
        return torch.cat([memory, valid[:, :, None]], dim=2).transpose(0, 1)

    @_jit_export
    def adapt(self, x: torch.Tensor) -> torch.Tensor:
        return x

    @_jit_export
    def decode_step(self, encoded: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        memory = encoded[:, :, :-1].transpose(0, 1)
        lengths = encoded[:, :, -1].sum(dim=0).round().to(torch.int64)
        logits: torch.Tensor = self.decoder(labels, memory, lengths)[:, -1]
        pad = torch.zeros(logits.shape[1], dtype=torch.bool, device=logits.device)
        pad[self.pad] = True
        logits = logits.masked_fill(pad[None, :], float("-inf"))
        # A line without visual tokens has nothing to read: it ends at once, as in native decoding.
        boundary = torch.zeros(logits.shape[1], dtype=torch.bool, device=logits.device)
        boundary[self.pad - 1] = True
        empty = (lengths == 0)[:, None]
        return torch.where(empty & boundary[None, :], 0.0, logits.masked_fill(empty, float("-inf")))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)


def network_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A :class:`CtcModel` state dict with the parameter names of :class:`PeroCtcNetwork`."""
    renames = (
        ("backbone.layers.", "blocks_2d."),
        ("encoder.layers.", "scales."),
        ("encoder.final_layer.", "final.0."),
        ("output.", "output_layer."),
    )
    mapped = {}
    for key, value in state.items():
        for old, new in renames:
            if key.startswith(old):
                mapped[new + key[len(old) :]] = value
                break
        else:
            raise ValueError(f"unexpected parameter {key}")
    return mapped


def encoder_decoder_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """An :class:`EncoderDecoderModel` state dict with the names of :class:`PeroEncoderDecoderNetwork`,
    without the auxiliary CTC head (it is used only in training)."""
    prefix = "encoder.core."
    return {
        ("encoder." + k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in state.items()
        if not k.startswith("ctc_output.")
    }


def network_from_bundle(directory: str | Path) -> PeroCtcNetwork | PeroEncoderDecoderNetwork:
    """The network of an inference bundle, in eval mode (weights checked strictly)."""
    root = Path(directory)
    bundle = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    weights = read_safetensors(root / bundle["weights"]["file"])
    network: PeroCtcNetwork | PeroEncoderDecoderNetwork
    if bundle.get("model_type") == "ctc":
        state = network_state(weights)
        network = PeroCtcNetwork(bundle["config"]["model"], int(state["output_layer.weight"].shape[0]))
    elif bundle.get("model_type") == "encoder_decoder":
        state = encoder_decoder_state(weights)
        network = PeroEncoderDecoderNetwork(
            bundle["config"]["model"], int(state["decoder.output.weight"].shape[0])
        )
    else:
        raise ValueError(f"{root}: unsupported model type {bundle.get('model_type')!r}")
    network.load_state_dict(state, strict=True)
    return network.eval()


def script_bundle(directory: str | Path, output: str | Path) -> str:
    """Write the TorchScript networks of a bundle, ``output`` and ``output.cpu`` (needs a torch with
    TorchScript, i.e. < 2.16). Returns the device ``output`` was scripted on: ``cuda`` or ``cpu``."""
    jit: Any = torch.jit
    if not hasattr(jit, "script"):
        raise RuntimeError(f"torch {torch.__version__} has no TorchScript (removed in 2.16)")
    network = network_from_bundle(directory)
    jit.script(network).save(f"{output}.cpu")
    if not torch.cuda.is_available():
        Path(output).write_bytes(Path(f"{output}.cpu").read_bytes())
        return "cpu"
    jit.script(network.cuda()).save(str(output))  # CTC: .cuda() flattens the recurrent weights for cuDNN
    return "cuda"


if __name__ == "__main__":
    print(script_bundle(sys.argv[1], sys.argv[2]))
