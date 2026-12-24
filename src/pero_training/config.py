"""Typed, versioned YAML configuration.

Every config file is validated against :class:`Config`. Unknown keys are errors (typos must not be ignored
silently). Each feature adds its own section here when it is implemented; there is no plugin registry.

The resolved config (defaults filled in, overrides applied) is what runs record and bundles store; see
``docs/configuration.md``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

#: Version of the config file format. Bump it when a change makes old files invalid or changes meaning.
CONFIG_FORMAT_VERSION: Literal[1] = 1


class ConfigError(ValueError):
    """A configuration file or override is invalid; the message says where and why."""


class Section(BaseModel):
    """Base class of all config sections: unknown keys are errors and values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RunConfig(Section):
    name: str | None = None
    seed: int = 0
    output_dir: Path | None = None


class PreprocessingConfig(Section):
    """Conversion of a stored line crop to model input; must be identical at training and inference."""

    line_height: int = Field(48, gt=0, description="Height of model input lines in pixels.")
    channel_order: Literal["bgr", "rgb"] = "bgr"


class TextConfig(Section):
    """Text normalization and handling of symbols outside the vocabulary (see docs/design/text.md)."""

    normalization: Literal["nfc", "identity"] = "nfc"
    unknown: Literal["error", "replace"] = Field(
        "error", description="'error' rejects unknown symbols; 'replace' maps them to unknown_symbol."
    )
    unknown_symbol: str = Field("\ufffd", min_length=1, max_length=1)


class CropConfig(Section):
    """Line cropping from page images (see pero_training/prepare/cropper.py and docs/data-preparation.md)."""

    height: int = Field(48, ge=8, description="Height of stored line crops in pixels.")
    mode: Literal["line_height", "ascender"] = "line_height"
    vertical_scale: float = Field(
        1.15, gt=0, description="line_height mode: multiple of the annotated heights."
    )
    baseline_position: float = Field(0.7, gt=0, lt=1, description="ascender mode: baseline row / height.")
    top_padding: float = Field(0.4, ge=0, description="ascender mode: extra space above the ascender height.")
    horizontal_padding: float = Field(
        0.0, ge=0, description="Extension of both baseline ends, as a fraction of the line height."
    )
    smoothing_sigma: float = Field(0.0, ge=0, description="Baseline smoothing in page pixels (0 = exact).")
    margin_vertical: float = Field(
        0.0,
        ge=0,
        le=1,
        description="Extra rows stored above and below each crop for training-time geometric augmentation, "
        "as a fraction of height (rounded to whole rows).",
    )
    margin_horizontal: float = Field(
        0.0,
        ge=0,
        le=1,
        description="Extra columns stored at both ends of each crop, as a fraction of height (rounded).",
    )
    min_width: int = Field(4, ge=1, description="Crops narrower than this are rejected.")


class Config(Section):
    format_version: Literal[1] = CONFIG_FORMAT_VERSION
    run: RunConfig = RunConfig()
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    text: TextConfig = TextConfig()
    crop: CropConfig = CropConfig()


def _format_validation_error(error: ValidationError, origin: str) -> str:
    lines = [f"invalid configuration in {origin}:"]
    for item in error.errors():
        location = ".".join(str(part) for part in item["loc"]) or "<root>"
        message = item["msg"]
        if item["type"] == "extra_forbidden":
            message = "unknown key (check spelling and section)"
        lines.append(f"  {location}: {message}")
    return "\n".join(lines)


def apply_override(data: dict[str, Any], override: str) -> None:
    """Apply one ``dotted.key=value`` override in place; ``value`` is parsed as YAML."""
    key, separator, raw_value = override.partition("=")
    if not separator or not key:
        raise ConfigError(f"override {override!r} must have the form section.key=value")
    parts = key.split(".")
    node = data
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"override {override!r}: {part!r} is not a section")
        node = child
    try:
        node[parts[-1]] = yaml.safe_load(raw_value)
    except yaml.YAMLError as error:
        problem = getattr(error, "problem", None) or "invalid YAML"
        raise ConfigError(f"override {override!r}: the value is not valid YAML ({problem})") from None


def config_from_dict(data: dict[str, Any], origin: str = "<dict>") -> Config:
    try:
        return Config.model_validate(data)
    except ValidationError as error:
        raise ConfigError(_format_validation_error(error, origin)) from None


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load and validate a config file (or the defaults when ``path`` is None), then apply overrides."""
    data: dict[str, Any] = {}
    origin = "<defaults>"
    if path is not None:
        origin = str(path)
        try:
            loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except OSError as error:
            raise ConfigError(f"cannot read config {path}: {error.strerror}") from None
        except yaml.YAMLError as error:
            raise ConfigError(f"config {path} is not valid YAML: {error}") from None
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"config {path} must contain a mapping at the top level")
        data = loaded
    for override in overrides or []:
        apply_override(data, override)
    if overrides:
        origin += " (with overrides)"
    return config_from_dict(data, origin)


def dump_config(config: Config) -> str:
    """The resolved config as YAML, with every default written out."""
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
