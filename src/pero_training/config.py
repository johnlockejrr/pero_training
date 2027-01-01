"""Typed, versioned YAML configuration.

Every config file is validated against :class:`Config`. Unknown keys are errors (typos must not be ignored
silently). Each feature adds its own section here when it is implemented; there is no plugin registry.

The resolved config (defaults filled in, overrides applied) is what runs record and bundles store; see
``docs/configuration.md``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    ValidationError,
    ValidationInfo,
    model_validator,
)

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
    cropper: Literal["curved-arc@1"] = Field(
        "curved-arc@1",
        description="Cropping algorithm and version (pero_training/prepare/transform.py); recorded with "
        "datasets and models. Not PERO OCR's cropper (see docs/export.md).",
    )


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
    stroke: PixelOperation = _operation(-0.5, 0.5, "stroke width: < 0 thinner, > 0 bolder ink (3x3 blend)")
    saturation: PixelOperation = _operation(0.5, 1.5, "colour saturation factor")
    grayscale: PixelOperation = _operation(1.0, 1.0, "blend towards the channel mean (1 = grey)")
    shading: PixelOperation = _operation(0.0, 0.3, "darkening at the dark end of an illumination ramp")
    binarize: PixelOperation = _operation(0.35, 0.65, "threshold between background and ink levels")
    quantize: PixelOperation = _operation(4, 16, "number of grey levels")
    invert: PixelOperation = _operation(1.0, 1.0, "light text on dark (the strength is unused)")
    speckle: PixelOperation = _operation(0.001, 0.005, "fraction of pixels set to black or white")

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
    "stroke": (-1.0, 1.0),
    "saturation": (0.0, 5.0),
    "grayscale": (0.0, 1.0),
    "shading": (0.0, 1.0),
    "binarize": (0.0, 1.0),
    "quantize": (2.0, 256.0),
    "invert": (0.0, 1.0),
    "speckle": (0.0, 0.5),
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
    return _leaves({k: v for k, v in resolved.items() if k not in ("preset", "preset_applied")})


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
    lists every value and ``preset_applied: true``, so a stored run does not depend on the preset
    definitions: a config with this marker, or read as resolved (``config_from_dict(..., resolved=True)``,
    for checkpoints and bundles stored before the marker existed), gets no preset values, and a key added
    after it was stored takes its default. A run started or resumed from it does not start operations
    added to its preset later."""

    preset: Literal["none", "printed", "handwriting"] = "none"
    preset_applied: bool = Field(
        False,
        description="Written as true in resolved config files: the preset's values are already filled in, "
        "and the preset is not applied again. A marker of the file; always false once read.",
    )
    geometry: GeometryAugmentation = GeometryAugmentation()
    pixel: PixelAugmentation = PixelAugmentation()

    @model_validator(mode="before")
    @classmethod
    def _apply_preset(cls, data: Any, info: ValidationInfo) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get("preset", "none"), str):
            return data  # field validation reports the error
        applied = bool(data.get("preset_applied")) or bool(info.context and info.context.get("resolved"))
        data = {k: v for k, v in data.items() if k != "preset_applied"}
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
        return data if applied else _merge(preset, data)


class EvaluationConfig(Section):
    """OCR evaluation (see pero_training/evaluation and docs/evaluation.md). Texts are normalized with
    ``text.normalization``."""

    relaxed: bool = Field(False, description="Also report scores after NFKC and case folding.")
    examples: int = Field(20, ge=0, description="Worst lines rendered to examples.png (0 = none).")


class ConvBlock(Section):
    """A VGG block: ``convs`` 3×3 convolutions with ``channels`` outputs and ``activation``, then max
    pooling by ``pool`` (rows, columns)."""

    channels: int = Field(gt=0)
    convs: int = Field(2, ge=1)
    pool: tuple[int, int] = (2, 2)
    activation: Literal["relu", "leaky_relu"] = "relu"

    @model_validator(mode="after")
    def _positive_pool(self) -> ConvBlock:
        if min(self.pool) < 1:
            raise ValueError("pool factors must be >= 1")
        return self


#: The convolutional part of PERO's ``VGG_LSTM_B64_L17_S4_CB4`` (horizontal stride 4).
_PERO_VGG_BLOCKS = (
    ConvBlock(channels=64, convs=2, pool=(2, 2)),
    ConvBlock(channels=128, convs=2, pool=(2, 2)),
    ConvBlock(channels=256, convs=3, pool=(2, 1)),
    ConvBlock(channels=512, convs=2, pool=(2, 1), activation="leaky_relu"),
)


class BackboneConfig(Section):
    """Image backbone: VGG blocks, then batch normalization and the maximum over the remaining rows
    (see pero_training/models/backbone.py). The horizontal stride is the product of the column pools."""

    type: Literal["vgg"] = "vgg"
    blocks: tuple[ConvBlock, ...] = Field(_PERO_VGG_BLOCKS, min_length=1)
    batch_norm: bool = True
    dropout: float = Field(0.1, ge=0, lt=1, description="Dropout after each block (training only).")


class EncoderConfig(Section):
    """Recurrent sequence encoder over the backbone features (see pero_training/models/sequence.py).

    ``multiscale_rnn``: bidirectional recurrent layers at ``scales`` temporal resolutions (1, 1/2, 1/4,
    ... by max pooling), upsampled and summed, then ``final_layers`` more bidirectional layers.
    ``none``: the backbone features are used directly."""

    type: Literal["multiscale_rnn", "none"] = "multiscale_rnn"
    cell: Literal["lstm", "gru"] = "lstm"
    hidden: int = Field(256, gt=0, description="Hidden size per direction.")
    layers: int = Field(2, ge=1, description="Layers per scale.")
    scales: int = Field(3, ge=1)
    final_layers: int = Field(1, ge=0)
    dropout: float = Field(0.0, ge=0, lt=1, description="Dropout between recurrent layers.")


class _TransformerStack(Section):
    dim: int = Field(256, gt=0, description="Model width (divisible by heads).")
    heads: int = Field(4, gt=0)
    layers: int = Field(4, ge=1)
    ff: int = Field(1024, gt=0, description="Hidden size of the feed-forward blocks.")
    dropout: float = Field(0.1, ge=0, lt=1, description="Dropout on attention and residual branches.")

    @model_validator(mode="after")
    def _heads_divide_dim(self) -> _TransformerStack:
        if self.dim % self.heads:
            raise ValueError(f"dim {self.dim} is not divisible by heads {self.heads}")
        return self


class TransformerEncoderConfig(_TransformerStack):
    """Self-attention sequence encoder (see pero_training/models/attention.py): a linear projection of
    the backbone features to ``dim``, sinusoidal positions of the visual tokens, ``layers`` pre-norm
    blocks over each sample's context tokens (batch padding is masked) and a final layer norm."""

    type: Literal["transformer"] = "transformer"


class DecoderConfig(_TransformerStack):
    """Autoregressive Transformer decoder of ``encoder_decoder`` models (see
    pero_training/models/attention.py): token embeddings with sinusoidal positions, ``layers`` pre-norm
    blocks (causal self-attention, cross-attention to the encoder's context tokens, feed-forward), a
    final layer norm and a linear output over the token layout (PERO's: text, boundary, padding)."""

    label_smoothing: float = Field(0.0, ge=0, lt=1, description="Label smoothing of the training loss.")
    max_length: int = Field(
        512, gt=0, description="Inference: most tokens generated per line, the end token included."
    )


class AuxiliaryCtcConfig(Section):
    """Auxiliary CTC loss on the encoder of an ``encoder_decoder`` model (training only): a 1D convolution
    of width ``model.output_kernel`` predicts the text per visual token, and ``weight`` times its
    length-normalized CTC loss is added to the decoder's loss. Inference and exports do not use it."""

    weight: float = Field(0.3, gt=0, description="Weight of the CTC loss relative to the decoder's loss.")


def _encoder_kind(value: Any) -> str:
    """Union tag of an encoder section; without ``type`` it is the default (recurrent) encoder."""
    kind = value.get("type") if isinstance(value, dict) else getattr(value, "type", None)
    return "transformer" if kind == "transformer" else "recurrent"


class ModelConfig(Section):
    """The recognition model. The defaults reproduce PERO's ``VGG_LSTM_B64_L17_S4_CB4`` CTC model
    (17.1M parameters with 511 characters).

    ``ctc``: backbone, sequence encoder and a 1D convolution to per-frame logits (``output_kernel``).
    ``encoder_decoder``: backbone, sequence encoder and an autoregressive ``decoder``; optionally an
    ``auxiliary_ctc`` loss on the encoder.
    ``decoder_only``: backbone and sequence encoder (usually ``none``) give a visual prefix of one
    Transformer stack (``decoder`` settings) that then generates the text (``prefix_attention``)."""

    type: Literal["ctc", "encoder_decoder", "decoder_only"] = "ctc"
    backbone: BackboneConfig = BackboneConfig()
    encoder: Annotated[
        Annotated[EncoderConfig, Tag("recurrent")] | Annotated[TransformerEncoderConfig, Tag("transformer")],
        Discriminator(_encoder_kind),
    ] = EncoderConfig()
    output_kernel: int = Field(3, ge=1, description="Width of the 1D convolution producing the logits (odd).")
    decoder: DecoderConfig | None = Field(
        None, description="encoder_decoder and decoder_only only (defaults filled in)."
    )
    prefix_attention: Literal["bidirectional", "causal"] = Field(
        "bidirectional",
        description="decoder_only: visual tokens attend to all visual tokens, or only to earlier ones.",
    )
    auxiliary_ctc: AuxiliaryCtcConfig | None = Field(
        None, description="encoder_decoder only: CTC loss on the encoder (default: none)."
    )

    @model_validator(mode="before")
    @classmethod
    def _default_decoder(cls, data: Any) -> Any:
        autoregressive = ("encoder_decoder", "decoder_only")
        if isinstance(data, dict) and data.get("type") in autoregressive and data.get("decoder") is None:
            data = {**data, "decoder": {}}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> ModelConfig:
        if self.output_kernel % 2 == 0:
            raise ValueError("output_kernel must be odd (centred on its frame)")
        if (self.type != "ctc") != (self.decoder is not None):
            raise ValueError(
                "model.decoder is required by types encoder_decoder and decoder_only, and allowed only there"
            )
        if self.auxiliary_ctc is not None and self.type != "encoder_decoder":
            raise ValueError("model.auxiliary_ctc is allowed only with type encoder_decoder")
        if self.prefix_attention != "bidirectional" and self.type != "decoder_only":
            raise ValueError("model.prefix_attention: causal is allowed only with type decoder_only")
        return self


class DatasetEntry(Section):
    """One prepared LMDB dataset of a training mixture (see pero_training/data/mixture.py)."""

    name: str = Field(min_length=1, pattern=r"^[^/]+$", description="Qualifies line IDs and sources.")
    path: Path
    weight: float = Field(1.0, ge=0, description="Relative probability of drawing from this dataset.")
    source_weights: dict[str, float] | None = Field(
        None,
        description="Relative probabilities of the sources within this dataset (by the source names stored "
        "in the dataset); every source with training lines must be listed. Default: lines are drawn "
        "uniformly from the whole dataset.",
    )
    alignments: Path | None = Field(
        None,
        description="Alignment set of this dataset (pero-training data align). Windows (data.windows) "
        "use only lines with an alignment: from this set or stored with the records (PAGE geometry).",
    )
    train_splits: tuple[str, ...] = Field(("train",), description="Splits used for training (may be empty).")
    validation_splits: tuple[str, ...] = Field((), description="Splits used for validation (may be empty).")

    @model_validator(mode="after")
    def _valid_source_weights(self) -> DatasetEntry:
        if self.source_weights is not None:
            if any(w < 0 for w in self.source_weights.values()):
                raise ValueError("source weights must not be negative")
            if not any(w > 0 for w in self.source_weights.values()):
                raise ValueError("at least one source weight must be positive")
        return self


class WindowsConfig(Section):
    """Multi-line windows in training and validation (see pero_training/data/windows.py and
    docs/windows.md). Lengths in model-input columns unless noted. Lines of a window are joined by a line
    break (``\\n``), which is added to the vocabulary of new models that use windows."""

    fraction: float = Field(
        0.0, ge=0, le=1, description="Share of training batches that are window batches (0 = none)."
    )
    width: int = Field(3072, gt=0, description="Window width (at most; the rest is right padding).")
    gap: int = Field(32, ge=0, description="Black columns between neighbouring lines.")
    min_lines: int = Field(2, ge=1, description="Windows showing fewer lines are rejected.")
    edge_margin: float = Field(
        0.1, ge=0, description="Least distance of a cut from the characters' spans (line heights)."
    )
    min_confidence: float = Field(
        0.5, ge=0, le=1, description="Least alignment confidence of the characters on both sides of a cut."
    )
    max_samples: int | None = Field(
        None,
        gt=0,
        description="Windows per batch (default: as many as data.max_pixels allows, at most "
        "data.max_samples).",
    )
    validation_windows: int = Field(
        0, ge=0, description="Windows drawn from the validation lines and evaluated at each validation."
    )


class DataConfig(Section):
    """Training and validation data: a weighted mixture of prepared datasets, batch limits and loading
    (see docs/training.md). Batch limits refer to padded model-input sizes."""

    datasets: tuple[DatasetEntry, ...] = ()
    max_samples: int = Field(32, gt=0, description="Lines per batch.")
    max_pixels: int | None = Field(None, gt=0, description="Padded pixels per batch (line_height x width).")
    max_target_length: int | None = Field(None, gt=0, description="Padded target tokens per batch.")
    validation_max_pixels: int | None = Field(
        None, gt=0, description="Pixel limit of validation batches (default: max_pixels)."
    )
    validation_lines: int | None = Field(
        None, gt=0, description="Validate on a fixed random subset of this many lines (default: all)."
    )
    workers: int = Field(4, ge=0, description="Loader worker processes per rank.")
    pool_size: int = Field(2048, gt=0, description="Samples sorted by width together when forming batches.")
    block_size: int = Field(1, gt=0, description="Shuffle blocks of consecutive samples (read locality).")
    replacement: bool = Field(False, description="Draw samples with replacement instead of per-pass.")
    windows: WindowsConfig = WindowsConfig()

    @model_validator(mode="after")
    def _unique_names(self) -> DataConfig:
        names = [d.name for d in self.datasets]
        if len(set(names)) != len(names):
            raise ValueError(f"dataset names must be unique, got {names}")
        return self

    @property
    def uses_windows(self) -> bool:
        """Whether training or validation uses windows (and the model needs the line separator)."""
        return self.windows.fraction > 0 or self.windows.validation_windows > 0


class OptimizerConfig(Section):
    """AdamW."""

    lr: float = Field(3e-4, gt=0, description="Peak learning rate.")
    weight_decay: float = Field(0.01, ge=0)
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = Field(1e-8, gt=0)


class ScheduleConfig(Section):
    """Learning rate schedule over optimizer steps: linear warmup from 0, then constant, cosine or linear
    decay to ``min_lr_ratio * lr`` at ``training.steps``."""

    type: Literal["constant", "cosine", "linear"] = "cosine"
    warmup_steps: int = Field(1000, ge=0)
    min_lr_ratio: float = Field(0.1, ge=0, le=1)


class ClearMLConfig(Section):
    """Optional ClearML reporting (``pip install pero-training[clearml]``); never required."""

    enabled: bool = False
    project: str = "pero_training"
    task: str | None = Field(None, description="Task name (default: run.name or the output directory name).")
    offline: bool = Field(False, description="Record locally without a server (ClearML offline mode).")


class LoraConfig(Section):
    """LoRA adapters (see pero_training/models/lora.py): the selected linear layers learn a low-rank update
    ``alpha / rank * B @ A``; every other original parameter is frozen unless listed in ``trainable``."""

    rank: int = Field(8, gt=0)
    alpha: float = Field(16.0, gt=0)
    dropout: float = Field(0.0, ge=0, lt=1, description="Dropout on the input of the low-rank update.")
    targets: tuple[str, ...] = Field(
        ("encoder.core.layers.*", "decoder.layers.*"),
        min_length=1,
        description="Glob patterns over module names selecting the linear layers that get adapters.",
    )
    trainable: tuple[str, ...] = Field(
        (), description="Parameter name prefixes trained besides the adapters (e.g. decoder.output)."
    )


class FinetuneConfig(Section):
    """What a run changes of its starting model (see docs/training.md#fine-tuning). Parameters are named as
    in the model's ``named_parameters()``, e.g. ``backbone.layers.0``, ``encoder``, ``decoder.output``;
    a prefix selects whole components (``encoder`` selects ``encoder.*``)."""

    freeze: tuple[str, ...] = Field(
        (), description="Parameter name prefixes not to train; BatchNorm statistics in them are kept as well."
    )
    lr_scale: dict[str, float] = Field(
        default_factory=dict,
        description="Learning rate factors by parameter name prefix (the longest matching prefix applies).",
    )
    extend_vocabulary: bool = Field(
        False,
        description="--init: append the symbols of training.vocabulary that the checkpoint lacks (and the "
        "line separator of windows) and resize the output layers; existing symbols keep their weights.",
    )

    lora: LoraConfig | None = Field(None, description="LoRA adapters (default: none).")

    @model_validator(mode="after")
    def _positive_scales(self) -> FinetuneConfig:
        if any(scale < 0 for scale in self.lr_scale.values()):
            raise ValueError("lr_scale factors must not be negative (0 trains nothing; use freeze)")
        return self


class TrainingConfig(Section):
    """The training loop (see pero_training/training and docs/training.md). Steps are optimizer steps;
    each consumes ``accumulate`` batches on every rank."""

    steps: int = Field(100_000, gt=0)
    accumulate: int = Field(1, gt=0, description="Batches per optimizer step and rank.")
    clip_norm: float | None = Field(5.0, gt=0, description="Gradient norm clipping (null = off).")
    optimizer: OptimizerConfig = OptimizerConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    precision: Literal["auto", "32-true", "bf16-mixed"] = Field(
        "auto", description="auto: bf16-mixed on GPUs supporting it, otherwise 32-true."
    )
    accelerator: Literal["auto", "cpu", "cuda"] = "auto"
    devices: int = Field(1, gt=0, description="Processes (GPUs) on this node; more than 1 runs DDP.")
    num_nodes: int = Field(1, gt=0)
    vocabulary: Path | None = Field(
        None,
        description="JSON list of symbols or a PERO ocr_engine.json; not needed with --init.",
    )
    log_every: int = Field(100, gt=0, description="Steps between log lines (and reporter scalars).")
    eval_every: int = Field(5000, gt=0, description="Steps between validations.")
    checkpoint_every: int = Field(5000, gt=0, description="Steps between latest-checkpoint saves.")
    max_skipped_steps: int = Field(
        100, gt=0, description="Stop after this many consecutive steps without an optimizer update."
    )
    tf32: bool = Field(True, description="Allow TF32 matrix multiplications and convolutions on GPUs.")
    host_threads: int | None = Field(
        1,
        gt=0,
        description="Torch CPU threads of each training process when it trains on a GPU (null: PyTorch's "
        "default, one per core). More threads only spin on the host's small operations.",
    )
    clearml: ClearMLConfig = ClearMLConfig()
    finetune: FinetuneConfig = FinetuneConfig()


class Config(Section):
    format_version: Literal[1] = CONFIG_FORMAT_VERSION
    run: RunConfig = RunConfig()
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    text: TextConfig = TextConfig()
    crop: CropConfig = CropConfig()
    augmentation: AugmentationConfig = AugmentationConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    training: TrainingConfig = TrainingConfig()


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


def config_from_dict(data: dict[str, Any], origin: str = "<dict>", resolved: bool = False) -> Config:
    """Validate a config. ``resolved``: ``data`` is a resolved config (a run's ``config.yaml``, the config of
    a checkpoint or bundle), whose augmentation preset must not fill in values again
    (`AugmentationConfig`)."""
    try:
        return Config.model_validate(data, context={"resolved": resolved})
    except ValidationError as error:
        raise ConfigError(_format_validation_error(error, origin)) from None


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None, resolved: bool = False
) -> Config:
    """Load and validate a config file (or the defaults when ``path`` is None), then apply overrides;
    ``resolved``: see :func:`config_from_dict`."""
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
    return config_from_dict(data, origin, resolved)


def dump_config(config: Config) -> str:
    """The resolved config as YAML, with every default written out and the augmentation preset marked as
    applied (`AugmentationConfig`)."""
    data = config.model_dump(mode="json")
    data["augmentation"]["preset_applied"] = True
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
