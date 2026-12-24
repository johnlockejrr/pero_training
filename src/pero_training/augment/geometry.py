"""Geometric augmentation of line crops: resampling a line as if the cropper had been given slightly
different line geometry (field model ported from michal-hradis/line_refinement).

For a plain crop of height ``H`` and width ``W`` with its baseline at row ``b``, the augmented line has
height ``H`` and width ``W_out ≈ W * horizontal_scale``. Output pixel ``(u, v)`` samples the stored image
(margins included) at

* ``x = margin_columns + source_x[u] + slant * (b - v)``;
* ``y = margin_rows + b + (v - b - shift[u]) / vertical_scale``.

``source_x`` integrates a positive, smoothly varying local speed and maps the output ends onto the plain
crop ends, so the line is never cut or extended horizontally; only slant uses the margin columns.
``shift`` is a constant plus a slowly wandering vertical offset. Vertical scaling is around the baseline.
Pixels beyond the stored image replicate its edge, so lines without margins (e.g. imported crops) can be
augmented too, with less realistic content at the edges.

The text is never changed. Alignment spans are mapped through ``source_x`` (exact at the baseline row);
crop geometry no longer describes the augmented image and is dropped.
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from pero_training.augment.fields import hierarchical_noise, log_uniform, mean_reverting_walk
from pero_training.config import GeometryAugmentation
from pero_training.contracts import LineRecord


@dataclasses.dataclass(frozen=True, slots=True)
class LineGeometry:
    """The transformation of one line; see the module docstring."""

    source_x: np.ndarray  # [W_out] plain-crop x of every output column (at the baseline row)
    shift: np.ndarray  # [W_out] vertical shift in pixels, positive moves the line down
    vertical_scale: float
    slant: float  # horizontal displacement per row above the baseline, in pixels

    @property
    def width(self) -> int:
        return int(self.source_x.shape[0])

    def maps(
        self, plain_height: int, baseline_row: float, margins: tuple[int, int]
    ) -> tuple[np.ndarray, ...]:
        """``map_x``, ``map_y`` ``[plain_height, width]`` into the stored image (margins included)."""
        rows = np.arange(plain_height, dtype=np.float64)[:, None]
        map_x = margins[1] + self.source_x[None, :] + self.slant * (baseline_row - rows)
        map_y = margins[0] + baseline_row + (rows - baseline_row - self.shift[None, :]) / self.vertical_scale
        return map_x.astype(np.float32), map_y.astype(np.float32)

    def map_x(self, x: np.ndarray, plain_width: int) -> np.ndarray:
        """Map x positions (pixel-edge coordinates, ``0 .. plain_width``) of the plain crop to the output
        (``0 .. width``), at the baseline row. Monotonic; the crop ends map to the output ends."""
        source = self.source_x
        source_edges = np.r_[0.0, (source[:-1] + source[1:]) / 2 + 0.5, float(plain_width)]
        output_edges = np.arange(self.width + 1, dtype=np.float64)
        return np.asarray(np.interp(x, source_edges, output_edges))


def source_positions(speed: np.ndarray, plain_width: int) -> np.ndarray:
    """Integrate a positive speed ``[W_out]`` into plain-crop x of the output columns, with the output
    ends at the crop ends (``0`` and ``plain_width - 1``)."""
    if len(speed) < 2:
        return np.zeros(len(speed))
    steps = 0.5 * (speed[:-1] + speed[1:])
    positions = np.r_[0.0, np.cumsum(steps)]
    return np.asarray(positions * ((plain_width - 1) / positions[-1]))


class GeometryAugmenter:
    """Draws and applies a :class:`LineGeometry` per record (see the module docstring)."""

    def __init__(self, config: GeometryAugmentation) -> None:
        self.config = config

    def sample(self, plain_width: int, plain_height: int, rng: np.random.Generator) -> LineGeometry:
        c = self.config
        h = float(plain_height)
        horizontal = log_uniform(rng, c.horizontal_scale)
        width = 1 if plain_width == 1 else max(2, round((plain_width - 1) * horizontal) + 1)
        log_speed = hierarchical_noise(
            width, rng, rms=c.stretch, base_period=c.stretch_period * h, limit=np.log(c.max_stretch)
        )
        speed = np.exp(log_speed)
        shift = mean_reverting_walk(
            width, rng, rms=c.wander * h, correlation_length=c.wander_length * h, limit=c.max_shift * h
        )
        shift = shift + rng.uniform(-c.shift, c.shift) * h
        peak = float(np.abs(shift).max())
        if peak > c.max_shift * h:
            shift *= c.max_shift * h / peak
        return LineGeometry(
            source_x=source_positions(speed, plain_width),
            shift=shift,
            vertical_scale=log_uniform(rng, c.vertical_scale),
            slant=float(np.clip(rng.normal(0.0, c.slant), -c.max_slant, c.max_slant)) if c.slant else 0.0,
        )

    def __call__(self, record: LineRecord, rng: np.random.Generator) -> LineRecord:
        """The augmented record, without margins, or the record unchanged when it is not drawn."""
        if self.config.probability <= 0 or rng.random() >= self.config.probability:
            return record
        geometry = self.sample(record.plain_width, record.plain_height, rng)
        return apply_geometry(record, geometry)


def baseline_row(record: LineRecord) -> float:
    """Baseline row of the plain crop: from the crop transform, else the middle row."""
    if record.geometry is not None:
        row = record.geometry.transform.get("baseline_row")
        if isinstance(row, int | float):
            return float(row)
    return (record.plain_height - 1) / 2


def apply_geometry(record: LineRecord, geometry: LineGeometry) -> LineRecord:
    map_x, map_y = geometry.maps(record.plain_height, baseline_row(record), record.margins)
    image = cv2.remap(
        record.image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    alignment = record.alignment
    if alignment is not None and alignment.spans:
        edges = np.array([[s.x_start, s.x_end] for s in alignment.spans], dtype=np.float64)
        mapped = np.clip(geometry.map_x(edges, record.plain_width), 0.0, geometry.width)
        spans = tuple(
            dataclasses.replace(span, x_start=float(a), x_end=float(b))
            for span, (a, b) in zip(alignment.spans, mapped, strict=True)
        )
        alignment = dataclasses.replace(alignment, spans=spans)
    return dataclasses.replace(
        record, image=np.ascontiguousarray(image), geometry=None, alignment=alignment, margins=(0, 0)
    )
