"""Typed, versioned YAML configuration.

Every config file is validated against :class:`Config`. Unknown keys are errors (typos must not be ignored
silently). Each feature adds its own section here when it is implemented; there is no plugin registry.

The resolved config (defaults filled in, overrides applied) is what runs record and bundles store; see
``docs/configuration.md``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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


class GeometryAugmentation(Section):
    """Training-time geometric augmentation of line crops, applied on the CPU in the loader workers (see
    pero_training/augment/geometry.py and docs/augmentation.md). Lengths are fractions of the line height,
    so the same values suit any crop height."""

    probability: float = Field(0.0, ge=0, le=1, description="Probability that a line is transformed.")
    vertical_scale: float = Field(
        1.0, ge=1, description="Maximum vertical scale factor, drawn log-uniformly from [1/x, x]."
    )
    horizontal_scale: float = Field(
        1.0, ge=1, description="Maximum horizontal scale factor (changes the line width), log-uniform."
    )
    shift: float = Field(0.0, ge=0, description="Maximum constant vertical shift (uniform).")
    wander: float = Field(0.0, ge=0, description="RMS of a slowly wandering vertical shift along the line.")
    wander_length: float = Field(3.0, gt=0, description="Correlation length of the wandering shift.")
    max_shift: float = Field(0.15, ge=0, description="Limit of the total vertical shift.")
    stretch: float = Field(0.0, ge=0, description="RMS of the log of the local horizontal speed.")
    stretch_period: float = Field(2.5, gt=0, description="Largest period of the local stretching.")
    max_stretch: float = Field(1.5, ge=1, description="Limit of the local horizontal speed factor.")
    slant: float = Field(0.0, ge=0, description="Standard deviation of the slant (columns per row).")
    max_slant: float = Field(0.35, ge=0, description="Limit of the slant (columns per row).")

    @property
    def width_factor(self) -> float:
        """The largest factor by which augmentation can widen a line (headroom for batch limits)."""
        return self.horizontal_scale if self.probability > 0 else 1.0


class PixelOperation(Section):
    """One pixel-level operation: applied to each sample with ``probability``, with its strength drawn
    uniformly from ``range``."""

    probability: float = Field(0.0, ge=0, le=1)
    range: tuple[float, float]

    @model_validator(mode="after")
    def _ordered(self) -> PixelOperation:
        if self.range[0] > self.range[1]:
            raise ValueError(f"range must be [low, high], got {list(self.range)}")
        return self


def _operation(low: float, high: float, description: str) -> Any:
    return Field(PixelOperation(range=(low, high)), description=description)


class PixelAugmentation(Section):
    """Training-time pixel augmentation of model-input batches, applied on the device (see
    pero_training/augment/pixel.py and docs/augmentation.md), except JPEG, which is applied to crops in
    the loader workers. Values refer to images in [0, 1] at the model input height."""

    low_resolution: PixelOperation = _operation(0.5, 0.8, "downscale-upscale factor")
    blur: PixelOperation = _operation(0.3, 1.0, "Gaussian blur sigma in pixels")
    motion_blur: PixelOperation = _operation(3, 5, "motion blur kernel size in pixels (odd)")
    contrast: PixelOperation = _operation(0.75, 1.3, "contrast factor around the line mean")
    brightness: PixelOperation = _operation(-0.08, 0.08, "brightness offset")
    gamma: PixelOperation = _operation(0.8, 1.25, "gamma exponent")
    tint: PixelOperation = _operation(0.92, 1.08, "per-channel gain")
    noise: PixelOperation = _operation(0.005, 0.03, "Gaussian noise standard deviation")
    jpeg: PixelOperation = _operation(40, 90, "JPEG quality (applied with OpenCV in the loader workers)")

    @model_validator(mode="before")
    @classmethod
    def _complete(cls, data: Any) -> Any:
        """Keys missing from a configured operation keep their defaults (e.g. only a probability)."""
        if not isinstance(data, dict):
            return data
        completed = dict(data)
        for name, value in data.items():
            field = cls.model_fields.get(name)
            if field is not None and isinstance(value, dict):
                completed[name] = {**field.get_default().model_dump(), **value}
        return completed

    @model_validator(mode="after")
    def _bounded(self) -> PixelAugmentation:
        """Strength ranges must lie within the meaningful bounds of each operation (catches typos)."""
        for name, (low, high) in _PIXEL_BOUNDS.items():
            first, last = getattr(self, name).range
            if first < low or last > high:
                raise ValueError(f"{name}.range must lie within [{low}, {high}], got {[first, last]}")
        return self


#: Allowed strength ranges of the pixel operations.
_PIXEL_BOUNDS: dict[str, tuple[float, float]] = {
    "low_resolution": (0.05, 1.0),
    "blur": (0.0, 10.0),
    "motion_blur": (1.0, 31.0),
    "contrast": (0.0, 5.0),
    "brightness": (-1.0, 1.0),
    "gamma": (0.05, 10.0),
    "tint": (0.0, 5.0),
    "noise": (0.0, 1.0),
    "jpeg": (1.0, 100.0),
}


_PIXEL_PRESET: dict[str, Any] = {
    "low_resolution": {"probability": 0.2},
    "blur": {"probability": 0.25},
    "motion_blur": {"probability": 0.1},
    "contrast": {"probability": 0.5},
    "brightness": {"probability": 0.5},
    "gamma": {"probability": 0.5},
    "tint": {"probability": 0.3},
    "noise": {"probability": 0.3},
    "jpeg": {"probability": 0.3},
}

#: Values of the augmentation presets; explicitly configured values take precedence.
AUGMENTATION_PRESETS: dict[str, dict[str, Any]] = {
    "none": {},
    "printed": {
        "geometry": {
            "probability": 0.8,
            "vertical_scale": 1.06,
            "horizontal_scale": 1.08,
            "shift": 0.03,
            "wander": 0.015,
            "wander_length": 5.0,
            "max_shift": 0.08,
            "stretch": 0.03,
            "max_stretch": 1.15,
            "slant": 0.04,
            "max_slant": 0.12,
        },
        "pixel": _PIXEL_PRESET,
    },
    "handwriting": {
        "geometry": {
            "probability": 0.9,
            "vertical_scale": 1.12,
            "horizontal_scale": 1.15,
            "shift": 0.05,
            "wander": 0.03,
            "wander_length": 3.0,
            "max_shift": 0.12,
            "stretch": 0.08,
            "max_stretch": 1.4,
            "slant": 0.15,
            "max_slant": 0.35,
        },
        "pixel": _PIXEL_PRESET,
    },
}


def _leaves(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts to ``{"a.b": value}``."""
    result: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, dict):
            result.update(_leaves(value, f"{prefix}{key}."))
        else:
            result[f"{prefix}{key}"] = value
    return result


def _preset_values(name: str) -> dict[str, Any]:
    """All flattened augmentation values that preset ``name`` resolves to (JSON types)."""
    resolved = AugmentationConfig.model_validate({"preset": name}).model_dump(mode="json")
    return _leaves({k: v for k, v in resolved.items() if k != "preset"})


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class AugmentationConfig(Section):
    """Training-time augmentation; never applied in validation, evaluation or inference.

    ``preset`` fills in the values it defines; values set explicitly take precedence. The resolved config
    lists every value, so a stored run does not depend on the preset definitions."""

    preset: Literal["none", "printed", "handwriting"] = "none"
    geometry: GeometryAugmentation = GeometryAugmentation()
    pixel: PixelAugmentation = PixelAugmentation()

    @model_validator(mode="before")
    @classmethod
    def _apply_preset(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get("preset", "none"), str):
            return data  # field validation reports the error
        preset = AUGMENTATION_PRESETS.get(data.get("preset", "none"))
        if not preset:
            return data
        # A preset has no effect when the config sets every value it defines to the values of another
        # preset (or the defaults): typically a full copy of configs/base.yaml with only the preset
        # changed, or a resolved config whose preset was changed. Intentional overrides do not match.
        explicit = _leaves({k: v for k, v in data.items() if k != "preset"})
        defined = _leaves(preset)
        if all(key in explicit for key in defined):
            for other in AUGMENTATION_PRESETS:
                values = _preset_values(other)
                if other != data["preset"] and all(explicit[k] == values[k] for k in defined):
                    warnings.warn(
                        f"augmentation.preset={data['preset']} has no effect: its values are all set "
                        f"explicitly, to those of preset {other!r} (remove the keys that should come from "
                        "the preset)",
                        UserWarning,
                        stacklevel=2,
                    )
                    break
        return _merge(preset, data)


class EvaluationConfig(Section):
    """OCR evaluation (see pero_training/evaluation and docs/evaluation.md). Texts are normalized with
    ``text.normalization``."""

    relaxed: bool = Field(False, description="Also report scores after NFKC and case folding.")
    examples: int = Field(20, ge=0, description="Worst lines rendered to examples.png (0 = none).")


class Config(Section):
    format_version: Literal[1] = CONFIG_FORMAT_VERSION
    run: RunConfig = RunConfig()
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    text: TextConfig = TextConfig()
    crop: CropConfig = CropConfig()
    augmentation: AugmentationConfig = AugmentationConfig()
    evaluation: EvaluationConfig = EvaluationConfig()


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
