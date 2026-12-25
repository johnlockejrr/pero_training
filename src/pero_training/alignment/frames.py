"""CTC frame sources for alignment: a model run on a batch of lines, giving per-frame CTC outputs whose
positions are in the input frame of each line (its first column at x = 0).

* :class:`EngineFrames`: an exported PERO OCR CTC engine (``ocr_engine.json``), run in the engine's input
  layout (lines 32 px from the left, padded; 4 columns per frame). A line's frames are those centred
  before the end of its 32 px of right padding: the frames the engine computes for it when it is the
  widest line of its batch.
* :class:`ModelFrames`: a CTC training checkpoint or inference bundle of this package, run natively
  (batch padding masked).

Both load what they need to name the model in alignment provenance: its file name and a digest of its
weights.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import torch

from pero_training.contracts import LineBatch, tokens_within
from pero_training.models.ctc import CtcModel, CtcOutput
from pero_training.text.normalization import NormalizationPolicy


class FrameSource(Protocol):
    @property
    def characters(self) -> Sequence[str]: ...  # text classes in order; the blank follows them
    @property
    def normalization(self) -> NormalizationPolicy: ...
    @property
    def line_height(self) -> int: ...
    @property
    def channel_order(self) -> str: ...
    @property
    def device(self) -> torch.device: ...
    @property
    def provenance(self) -> str: ...

    def __call__(self, batch: LineBatch) -> CtcOutput: ...


def file_digest(paths: Sequence[Path]) -> str:
    """SHA-256 (hex, 16 characters) of the contents of ``paths`` in the given order."""
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()[:16]


class EngineFrames:
    """CTC outputs of an exported PERO OCR CTC engine (needs a torch that loads TorchScript, < 2.16)."""

    def __init__(self, engine: str | Path, device: str | torch.device = "cpu") -> None:
        import json

        from pero_training.config import TextConfig
        from pero_training.models.pero import PeroEngineRecognizer, engine_metadata

        path = Path(engine)
        self.device = torch.device(device)
        self.recognizer = PeroEngineRecognizer.load(path, self.device)
        self.characters = tuple(self.recognizer.characters)
        self.line_height = self.recognizer.height
        self.channel_order = "bgr"
        text = engine_metadata(path).get("text")
        # Engines without our metadata (e.g. the PERO universal models) use NFC texts (decision 0003).
        self.normalization = (
            NormalizationPolicy(TextConfig.model_validate(text).normalization)
            if text is not None
            else NormalizationPolicy.NFC
        )
        checkpoint = Path(json.loads(path.read_text(encoding="utf-8"))["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = path.parent / checkpoint
        if self.device.type == "cpu":  # the file the engine loads on the CPU
            checkpoint = Path(f"{checkpoint}.cpu")
        # The engine configuration (characters, height, ...) and the weights the engine loads.
        self.provenance = (
            f"engine={path.parent.name} config={file_digest([path])} weights={file_digest([checkpoint])}"
        )

    def __call__(self, batch: LineBatch) -> CtcOutput:
        from pero_training.models.pero import LINE_PADDING, SUBSAMPLING

        logits = self.recognizer.logits(batch).transpose(1, 2)
        offset = SUBSAMPLING / 2 - LINE_PADDING
        lengths = tokens_within(batch.context_widths() + LINE_PADDING, SUBSAMPLING, offset)
        lengths = lengths.clamp(max=logits.shape[1]).to(logits.device)
        return CtcOutput(logits, lengths, float(SUBSAMPLING), offset)


class ModelFrames:
    """CTC outputs of a CTC checkpoint or inference bundle of this package, in eval mode."""

    def __init__(
        self, path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype | None = None
    ) -> None:
        from pero_training.models.bundle import load_model

        source = Path(path)
        self.device = torch.device(device)
        loaded = load_model(source, self.device)
        if not isinstance(loaded.model, CtcModel):
            raise ValueError(f"{source} is not a CTC model; alignment needs CTC outputs")
        self.model = loaded.model.eval()
        self.dtype = dtype
        tokenizer = loaded.tokenizer
        self.characters = tuple(tokenizer.vocabulary.symbols)
        self.normalization = tokenizer.normalization
        self.line_height = loaded.config.preprocessing.line_height
        self.channel_order = loaded.config.preprocessing.channel_order
        files = sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else [source]
        self.provenance = f"model={source.name} weights={file_digest(files)}"

    def __call__(self, batch: LineBatch) -> CtcOutput:
        images = batch.images.to(self.device)
        widths = batch.context_widths().to(self.device)
        with torch.no_grad(), torch.autocast(self.device.type, self.dtype, enabled=self.dtype is not None):
            output: CtcOutput = self.model(images, widths)
        return output


def load_frames(
    path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype | None = None
) -> EngineFrames | ModelFrames:
    """An engine (``*.json``) or a checkpoint/bundle of this package."""
    if str(path).endswith(".json"):
        if dtype is not None:
            raise ValueError("PERO engines run in fp32")
        return EngineFrames(path, device)
    return ModelFrames(path, device, dtype)
