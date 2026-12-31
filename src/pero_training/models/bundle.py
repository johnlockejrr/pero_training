"""Self-contained inference bundles: what a trained model needs at inference time, and nothing else.

A bundle is a directory::

    bundle.json          format and version, model type, the inference config sections (model,
                         preprocessing, text, crop), the tokenizer, the weights file and its SHA-256
    model.safetensors    the weights (no pickled code)

Unlike a training checkpoint (`pero_training.models.checkpoint`) it holds no optimizer state, no training
config and no data references. A bundle is written into a new or empty directory through a staging
directory (:func:`staged_directory`), so it is complete or absent. See docs/export.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from pero_training.config import Config, ConfigError, config_from_dict
from pero_training.data.writing import write_json_atomic
from pero_training.models.checkpoint import CheckpointError, LoadedModel, check_consistency, load_checkpoint
from pero_training.models.factory import OcrModel, build_model
from pero_training.text.tokenizer import CharTokenizer, TokenizationError

BUNDLE_FORMAT = "pero_training.bundle"
BUNDLE_FORMAT_VERSION = 1
BUNDLE_FILE = "bundle.json"
WEIGHTS_FILE = "model.safetensors"
#: Config sections that define a model at inference time.
INFERENCE_SECTIONS = ("model", "preprocessing", "text", "crop")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def staged_directory(directory: str | Path) -> Iterator[Path]:
    """Build an output directory in a staging directory next to it and move it into place when the
    ``with`` block succeeds; on failure the staging directory is removed. ``directory`` must not exist or
    be empty, so files of different exports are never mixed."""
    target = Path(directory)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise CheckpointError(f"{target} exists and is not an empty directory; export into a new directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.partial-", dir=target.parent))
    try:
        yield staging
        staging.chmod(0o777 & ~_umask())  # mkdtemp creates it private
        if target.exists():
            target.rmdir()
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _umask() -> int:
    umask = os.umask(0)
    os.umask(umask)
    return umask


def save_bundle(
    directory: str | Path,
    config: Config,
    tokenizer: CharTokenizer,
    model: OcrModel,
    info: dict[str, Any] | None = None,
) -> Path:
    """Write the inference bundle of ``model`` into ``directory``, which must not exist or be empty
    (:func:`staged_directory`). ``info`` is stored as provenance (e.g. the source checkpoint and step)."""
    check_consistency(config, tokenizer, model)
    with staged_directory(directory) as root:
        write_bundle(root, config, tokenizer, model, info)
    return Path(directory)


def write_bundle(
    root: Path,
    config: Config,
    tokenizer: CharTokenizer,
    model: OcrModel,
    info: dict[str, Any] | None = None,
) -> None:
    """Write the bundle files into the existing directory ``root`` (no staging)."""
    check_consistency(config, tokenizer, model)
    weights = root / WEIGHTS_FILE
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(state, str(weights))
    weights.chmod(0o666 & ~_umask())  # safetensors creates the file private
    data = config.model_dump(mode="json")
    write_json_atomic(
        root / BUNDLE_FILE,
        {
            "format": BUNDLE_FORMAT,
            "format_version": BUNDLE_FORMAT_VERSION,
            "model_type": config.model.type,
            "config": {section: data[section] for section in INFERENCE_SECTIONS},
            "tokenizer": tokenizer.to_dict(),
            "weights": {"file": WEIGHTS_FILE, "sha256": _sha256(weights)},
            "info": info or {},
        },
    )


def load_bundle(directory: str | Path, map_location: str | torch.device = "cpu") -> LoadedModel:
    """Rebuild the model of a bundle; verifies the format and the weights' checksum. The returned config
    has the bundle's inference sections and defaults elsewhere."""
    root = Path(directory)
    path = root / BUNDLE_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointError(f"cannot read bundle {path}: {error}") from None
    if data.get("format") != BUNDLE_FORMAT:
        raise CheckpointError(f"{root} is not a pero_training bundle")
    if data.get("format_version") != BUNDLE_FORMAT_VERSION:
        raise CheckpointError(
            f"{root}: bundle format version {data.get('format_version')} is not supported "
            f"(expected {BUNDLE_FORMAT_VERSION})"
        )
    weights = root / data["weights"]["file"]
    if not weights.exists() or _sha256(weights) != data["weights"]["sha256"]:
        raise CheckpointError(f"{root}: the weights file is missing or does not match its checksum")
    try:
        config = config_from_dict(dict(data["config"]), origin=f"{path} (stored config)", resolved=True)
        tokenizer = CharTokenizer.from_dict(data["tokenizer"])
    except (ConfigError, TokenizationError, KeyError) as error:
        raise CheckpointError(f"{root}: {error}") from None
    model = build_model(config.model, tokenizer)
    check_consistency(config, tokenizer, model)
    model.load_state_dict(load_file(str(weights)))
    return LoadedModel(config, tokenizer, model.to(map_location), None)


def load_model(path: str | Path, map_location: str | torch.device = "cpu") -> LoadedModel:
    """A training checkpoint (file) or an inference bundle (directory with ``bundle.json``)."""
    source = Path(path)
    if source.is_dir():
        return load_bundle(source, map_location)
    return load_checkpoint(source, map_location)
