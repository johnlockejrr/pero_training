"""The PERO OCR inference network of a CTC inference bundle; standalone: imports only torch and stdlib.

TorchScript, the format PERO OCR loads, was removed from PyTorch in 2.16, while pero-ocr 0.8.0 itself
requires ``torch<2.14``. This module can therefore also be run as a script by the Python of another
environment (typically the pero-ocr one) to write the TorchScript file with that environment's torch::

    python -I pero_network.py BUNDLE_DIRECTORY OUTPUT.pt

It writes ``OUTPUT.pt.cpu`` (CPU) and ``OUTPUT.pt``. The latter is scripted on a CUDA device when one is
available: there the recurrent weights are flattened into cuDNN's buffer layout, and the file keeps
that layout, so the engine does not repack the weights on every call. Without a GPU, ``OUTPUT.pt`` is
the CPU file (correct, but slower on GPUs). The last line printed is ``gpu`` or ``cpu``.

It rebuilds the network from ``bundle.json`` and ``model.safetensors`` (read without the safetensors
package). The network processes the full input width without masking, which is what the native
:class:`~pero_training.models.ctc.CtcModel` computes for one line that fills its batch; the parity with
the native model is tested (tests/test_export.py). See docs/export.md.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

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


class PeroCtcNetwork(nn.Module):
    """``[N, 3, H, W]`` (float, BGR, 0–1) → logits ``[N, classes, W / stride]`` for a CTC ``model``
    config section. Valid for widths whose frame count is a multiple of ``2^(scales - 1)``."""

    def __init__(self, model: dict[str, Any], classes: int) -> None:
        super().__init__()
        backbone, encoder = model["backbone"], model["encoder"]
        layers: list[nn.Module] = []
        channels = 3
        for block in backbone["blocks"]:  # the layer order of VggBackbone (equal state dict indices)
            for _ in range(block["convs"]):
                layers.append(nn.Conv2d(channels, block["channels"], 3, padding=1))
                layers.append(nn.ReLU() if block.get("activation", "relu") == "relu" else nn.LeakyReLU())
                channels = block["channels"]
            layers.append(nn.MaxPool2d(tuple(block["pool"]), tuple(block["pool"])))
            layers.append(nn.Dropout(0.0))
        if backbone["batch_norm"]:
            layers.append(nn.BatchNorm2d(channels))
        self.blocks_2d = nn.Sequential(*layers)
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


def network_from_bundle(directory: str | Path) -> PeroCtcNetwork:
    """The network of a CTC inference bundle, in eval mode (weights checked strictly)."""
    root = Path(directory)
    bundle = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    if bundle.get("model_type") != "ctc":
        raise ValueError(f"{root}: not a CTC bundle")
    state = network_state(read_safetensors(root / bundle["weights"]["file"]))
    network = PeroCtcNetwork(bundle["config"]["model"], int(state["output_layer.weight"].shape[0]))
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
    jit.script(network.cuda()).save(str(output))  # .cuda() flattens the recurrent weights for cuDNN
    return "cuda"


if __name__ == "__main__":
    print(script_bundle(sys.argv[1], sys.argv[2]))
