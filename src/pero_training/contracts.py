"""Shared data contracts between data preparation, models, training, evaluation and export.

The contracts are deliberately small, plain Python/PyTorch types. Their semantics (shapes, coordinate
frames, text offsets) are documented in ``docs/design/contracts.md``; keep the two in sync.

Conventions used throughout:

* Images of line crops are ``uint8`` arrays of shape ``[height, width, 3]`` in **BGR** channel order
  (the order OpenCV reads and PERO OCR feeds its networks).
* Text offsets are Python ``str`` indices, i.e. Unicode code point offsets into the *raw* transcription,
  half-open ``[start, end)``.
* Horizontal positions are floats in pixels of a named coordinate frame (see :class:`LinePlacement` and
  :class:`VisualSequence`); ``x`` grows to the right.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch


class ContractError(ValueError):
    """A value violates a documented data contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


# ---------------------------------------------------------------------------------------------------------
# Alignment of transcription text to positions in a line crop.
# ---------------------------------------------------------------------------------------------------------


class AlignmentSource(enum.StrEnum):
    """Where an alignment comes from. Sources differ in reliability and must not be mixed silently."""

    CTC = "ctc"  # forced alignment with a CTC model: approximate positions, not glyph extents
    PAGE_GLYPH = "page_glyph"  # glyph geometry from PAGE XML
    PAGE_WORD = "page_word"  # word geometry from PAGE XML
    SYNTHETIC = "synthetic"  # exact positions known from rendering


class AlignmentStatus(enum.StrEnum):
    ALIGNED = "aligned"  # every character of the raw text is covered by a span
    PARTIAL = "partial"  # some text ranges have no reliable span (they are simply not covered)
    FAILED = "failed"  # alignment was attempted and rejected; no spans


@dataclass(frozen=True, slots=True)
class AlignedSpan:
    """A text range ``[text_start, text_end)`` of the raw transcription and its horizontal extent.

    ``x_start``/``x_end`` are in the crop frame (pixels of the stored line crop). A span may cover several
    code points (combining marks, ligatures, words); ranges that cannot be split reliably must be kept as
    one span instead of being split by guessing.
    """

    text_start: int
    text_end: int
    x_start: float
    x_end: float
    confidence: float | None = None

    def __post_init__(self) -> None:
        _require(
            0 <= self.text_start < self.text_end, f"invalid text range [{self.text_start}, {self.text_end})"
        )
        _require(self.x_start <= self.x_end, f"invalid x range [{self.x_start}, {self.x_end}]")
        if self.confidence is not None:
            _require(0.0 <= self.confidence <= 1.0, f"confidence {self.confidence} outside [0, 1]")


@dataclass(frozen=True, slots=True)
class Alignment:
    """Alignment of a line's raw transcription to its crop.

    Spans are ordered by ``text_start`` and do not overlap in text. For the supported left-to-right reading
    order their x ranges are monotonic as well; this is validated by :meth:`validate_for`.
    """

    source: AlignmentSource
    status: AlignmentStatus
    spans: tuple[AlignedSpan, ...] = ()
    provenance: str = ""  # e.g. model identifier and aligner version

    def __post_init__(self) -> None:
        if self.status is AlignmentStatus.FAILED:
            _require(not self.spans, "a failed alignment must not carry spans")
        else:
            _require(bool(self.spans), f"alignment with status {self.status} needs at least one span")
        for previous, current in zip(self.spans, self.spans[1:], strict=False):
            _require(previous.text_end <= current.text_start, "spans must be ordered and not overlap in text")
            _require(
                previous.x_start <= current.x_start, "span x positions must be monotonic (left-to-right)"
            )

    def validate_for(self, text: str, crop_width: int) -> None:
        """Check that the spans fit the given raw text and crop width and that the status is truthful."""
        for span in self.spans:
            _require(span.text_end <= len(text), f"span text range ends at {span.text_end} > len(text)")
            _require(
                span.x_start >= 0.0 and span.x_end <= crop_width,
                f"span x range [{span.x_start}, {span.x_end}] outside crop width {crop_width}",
            )
        if self.status is AlignmentStatus.ALIGNED:
            covered = sum(span.text_end - span.text_start for span in self.spans)
            _require(covered == len(text), "status 'aligned' requires the spans to cover the whole text")

    def spans_within(self, x_start: float, x_end: float) -> tuple[AlignedSpan, ...]:
        """Spans that lie completely inside the horizontal interval ``[x_start, x_end]``."""
        return tuple(s for s in self.spans if s.x_start >= x_start and s.x_end <= x_end)


# ---------------------------------------------------------------------------------------------------------
# Line records: one rectified line crop with its transcription and provenance.
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CropGeometry:
    """How a line crop was produced from a page.

    ``transform`` holds the cropper-specific parameters that map crop points to page points; its layout is
    defined by ``cropper`` (name and version). Records without page geometry (pre-cropped imports) have
    ``geometry=None``.
    """

    cropper: str
    page_width: int
    page_height: int
    transform: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LineRecord:
    """A single text line as stored in a dataset.

    ``text`` is the original transcription, kept losslessly (no normalization). Normalization for training
    or evaluation is applied later and must keep an offset mapping back to this text.
    """

    line_id: str
    image: np.ndarray
    text: str
    document_id: str | None = None
    page_id: str | None = None
    reading_order: int | None = None  # index of the line in the page's reading order
    source: str | None = None  # dataset/source name, used for weighting and per-source metrics
    geometry: CropGeometry | None = None
    alignment: Alignment | None = None

    def __post_init__(self) -> None:
        _require(bool(self.line_id), "line_id must not be empty")
        _require(isinstance(self.image, np.ndarray), "image must be a numpy array")
        _require(
            self.image.dtype == np.uint8 and self.image.ndim == 3 and self.image.shape[2] == 3,
            f"line {self.line_id}: image must be uint8 [height, width, 3] BGR, got "
            f"{self.image.dtype} {self.image.shape}",
        )
        _require(self.image.shape[0] > 0 and self.image.shape[1] > 0, f"line {self.line_id}: empty image")
        if self.reading_order is not None:
            _require(self.reading_order >= 0, f"line {self.line_id}: reading_order must be >= 0")
        if self.alignment is not None:
            self.alignment.validate_for(self.text, self.width)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


# ---------------------------------------------------------------------------------------------------------
# Model input: batches of lines and the coordinate mapping from crops to the padded input.
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LinePlacement:
    """Where a crop lies in the model-input frame: ``x_input = left_pad + scale * x_crop``.

    ``valid_width`` is the width of the resized crop in input pixels; everything outside
    ``[left_pad, left_pad + valid_width)`` is padding.
    """

    scale: float
    left_pad: int
    valid_width: int

    def __post_init__(self) -> None:
        _require(self.scale > 0, "scale must be positive")
        _require(self.left_pad >= 0 and self.valid_width > 0, "invalid placement")

    def crop_to_input(self, x_crop: float) -> float:
        return self.left_pad + self.scale * x_crop

    def input_to_crop(self, x_input: float) -> float:
        return (x_input - self.left_pad) / self.scale


@dataclass(frozen=True, slots=True)
class LineBatch:
    """A padded batch of preprocessed lines.

    * ``images``: float tensor ``[B, 3, H, W]`` (channel order and value range per preprocessing config).
    * ``placements``: per-line mapping from crop to input coordinates; the valid region of line ``i`` is
      ``[left_pad, left_pad + valid_width)``.
    * ``line_ids``/``texts``: per-line identifiers and raw transcriptions (``texts`` may be empty at
      inference).
    """

    images: torch.Tensor
    placements: tuple[LinePlacement, ...]
    line_ids: tuple[str, ...]
    texts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(self.images.ndim == 4 and self.images.shape[1] == 3, "images must be [B, 3, H, W]")
        batch, width = self.images.shape[0], self.images.shape[3]
        _require(
            len(self.placements) == batch and len(self.line_ids) == batch, "per-line fields must have B items"
        )
        _require(not self.texts or len(self.texts) == batch, "texts must be empty or have B items")
        for placement in self.placements:
            _require(placement.left_pad + placement.valid_width <= width, "placement exceeds padded width")

    @property
    def batch_size(self) -> int:
        return int(self.images.shape[0])

    def valid_mask(self) -> torch.Tensor:
        """Bool tensor ``[B, W]``, True on columns that belong to the line (not padding)."""
        columns = torch.arange(self.images.shape[3], device=self.images.device)
        starts = torch.tensor([p.left_pad for p in self.placements], device=self.images.device)
        ends = starts + torch.tensor([p.valid_width for p in self.placements], device=self.images.device)
        return (columns[None, :] >= starts[:, None]) & (columns[None, :] < ends[:, None])


@dataclass(frozen=True, slots=True)
class TargetBatch:
    """Padded token targets for a batch: ``ids`` ``[B, L]`` int64, ``lengths`` ``[B]`` int64.

    Positions ``>= lengths[i]`` hold ``pad_id`` and must be ignored by losses. Special tokens (blank, BOS,
    EOS, PAD) are defined by the tokenizer, never by the data.
    """

    ids: torch.Tensor
    lengths: torch.Tensor
    pad_id: int

    def __post_init__(self) -> None:
        _require(self.ids.ndim == 2 and self.ids.dtype == torch.int64, "ids must be int64 [B, L]")
        _require(
            self.lengths.ndim == 1
            and self.lengths.shape[0] == self.ids.shape[0]
            and self.lengths.dtype == torch.int64,
            "lengths must be int64 [B]",
        )
        _require(bool((self.lengths <= self.ids.shape[1]).all()), "a length exceeds the padded target length")


# ---------------------------------------------------------------------------------------------------------
# Model internals: visual token sequences produced by backbones / encoders.
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VisualSequence:
    """Output of a backbone or sequence encoder: one feature vector per horizontal position.

    * ``features``: ``[B, T, D]``.
    * ``lengths``: ``[B]`` int64, number of valid tokens per line; tokens ``>= lengths[i]`` are padding.
    * Token ``t`` is centred at input-frame x ``offset + t * stride`` (pixels of the padded model input).
      ``stride`` is the horizontal subsampling factor of the network.
    """

    features: torch.Tensor
    lengths: torch.Tensor
    stride: float
    offset: float = 0.0

    def __post_init__(self) -> None:
        _require(self.features.ndim == 3, "features must be [B, T, D]")
        _require(
            self.lengths.ndim == 1 and self.lengths.shape[0] == self.features.shape[0], "lengths must be [B]"
        )
        _require(self.stride > 0, "stride must be positive")

    def padding_mask(self) -> torch.Tensor:
        """Bool tensor ``[B, T]``, True on padding tokens (the convention of PyTorch attention masks)."""
        positions = torch.arange(self.features.shape[1], device=self.features.device)
        return positions[None, :] >= self.lengths.to(self.features.device)[:, None]

    def token_to_input_x(self, token: float) -> float:
        return self.offset + token * self.stride


# ---------------------------------------------------------------------------------------------------------
# Inference results, shared by all model families.
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TokenSpan:
    """A recognised text range ``[text_start, text_end)`` of the predicted transcript and, when the model
    provides it, its horizontal extent in the crop frame and confidence."""

    text_start: int
    text_end: int
    x_start: float | None = None
    x_end: float | None = None
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class InferenceResult:
    line_id: str
    text: str
    confidence: float | None = None  # line-level confidence in [0, 1], when available
    spans: Sequence[TokenSpan] = ()
