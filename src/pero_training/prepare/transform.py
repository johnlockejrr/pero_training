"""Rectification of curved text lines (ported from michal-hradis/line_refinement).

A line is defined by its baseline polyline in page coordinates. The baseline is interpolated as a smooth
parametric curve and resampled at equal arc-length steps; crop column ``u`` is the baseline point at arc
length ``u / x_scale`` and crop row ``v`` lies on the local baseline normal at signed distance
``(v - baseline_row) / scale`` page pixels (positive below the baseline). The mapping works in both
directions, for curved lines too, so positions in crops can be mapped to pages and back.

Coordinates follow the image convention: ``x`` to the right, ``y`` down; pixel centres at integers.

A crop may carry margins: ``margin_rows`` extra rows above and below and ``margin_columns`` extra columns
at both ends, sampled at the same scale (the columns continue straight along the end tangents). The line
crop itself (the *plain* crop) is then the centre of the image, pixel-identical to a crop without
margins. Crop coordinates always refer to the plain crop: margin pixels have ``u < 0`` or ``u > width - 1``
and ``v < 0`` or ``v > height - 1``.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator, UnivariateSpline

#: Name and version of the transform; stored with every crop so that its parameters can be interpreted.
TRANSFORM_NAME = "curved-arc"
TRANSFORM_VERSION = 1


class TransformError(ValueError):
    """The line geometry does not define a valid transform (too short, degenerate, ...)."""


class CurvedLineTransform:
    """Mapping between a page and a rectified line crop of fixed ``height``.

    Parameters
    ----------
    baseline:
        ``[N, 2]`` baseline points ``(x, y)`` in page pixels, in reading order (left to right).
    top:
        Page distance above the baseline that maps to crop rows ``0 .. baseline_row``; it sets the
        vertical scale ``scale = baseline_row / top`` (crop pixels per page pixel).
    height:
        Crop height in pixels.
    baseline_row:
        Crop row of the baseline, ``0 < baseline_row < height - 1``.
    x_scale:
        Crop pixels per page pixel along the baseline; defaults to ``scale`` (no anisotropic stretch).
    smoothing_sigma:
        0 interpolates the baseline exactly (PCHIP); a positive value fits smoothing splines with about
        this many pixels of deviation, to suppress annotation jitter.
    margin_rows, margin_columns:
        Extra rows above and below and extra columns at both ends of the cropped image (see the module
        docstring); ``height`` and ``width`` stay the size of the plain crop.
    """

    def __init__(
        self,
        baseline: np.ndarray,
        top: float,
        height: int,
        baseline_row: float,
        x_scale: float | None = None,
        smoothing_sigma: float = 0.0,
        arc_sample_step: float = 1.0,
        margin_rows: int = 0,
        margin_columns: int = 0,
    ) -> None:
        points = np.asarray(baseline, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise TransformError("baseline must have shape [N, 2]")
        if len(points) > 1:
            keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]
            points = points[keep]
        if len(points) < 2:
            raise TransformError("baseline needs at least two distinct points")
        if not top > 0:
            raise TransformError(f"top must be positive, got {top}")
        if height < 2:
            raise TransformError("height must be at least 2")
        if margin_rows < 0 or margin_columns < 0:
            raise TransformError("margins must not be negative")
        if not 0 < baseline_row < height - 1:
            raise TransformError(f"baseline_row {baseline_row} must lie inside the crop height {height}")

        self.baseline = points
        self.top = float(top)
        self.height = int(height)
        self.baseline_row = float(baseline_row)
        self.scale = self.baseline_row / self.top
        self.x_scale = float(x_scale) if x_scale is not None else self.scale
        if not self.x_scale > 0:
            raise TransformError("x_scale must be positive")
        self.smoothing_sigma = float(smoothing_sigma)
        self.arc_sample_step = float(arc_sample_step)

        # Parametrize the supplied points by polyline length and interpolate a smooth curve.
        nodes = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        polyline_length = float(nodes[-1])
        if self.smoothing_sigma > 0 and len(points) >= 4:
            budget = 0.5 * len(points) * self.smoothing_sigma**2
            degree = min(3, len(points) - 1)
            curve_x: Any = UnivariateSpline(nodes, points[:, 0], k=degree, s=budget)
            curve_y: Any = UnivariateSpline(nodes, points[:, 1], k=degree, s=budget)
        else:
            curve_x = PchipInterpolator(nodes, points[:, 0])
            curve_y = PchipInterpolator(nodes, points[:, 1])

        # Sample densely to measure the true arc length, then resample at equal arc-length steps.
        dense_count = max(16, int(np.ceil(polyline_length / max(self.arc_sample_step, 0.1))) + 1)
        parameter = np.linspace(0.0, polyline_length, dense_count)
        dense_x, dense_y = curve_x(parameter), curve_y(parameter)
        dense_arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(dense_x), np.diff(dense_y)))]
        self.length = float(dense_arc[-1])
        if self.length <= 0:
            raise TransformError("baseline has zero length")

        self.width = max(2, round(self.length * self.x_scale) + 1)
        arc = np.linspace(0.0, self.length, self.width)
        center = np.column_stack([np.interp(arc, dense_arc, dense_x), np.interp(arc, dense_arc, dense_y)])
        tangent = np.gradient(center, axis=0, edge_order=2 if self.width >= 3 else 1)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])  # points below the line
        self.margin_rows = int(margin_rows)
        self.margin_columns = int(margin_columns)
        m = self.margin_columns
        if m:  # margin columns continue straight along the end tangents, one column step apart
            step = self.length / (self.width - 1) * np.arange(1, m + 1, dtype=np.float64)[:, None]
            before = center[0] - step[::-1] * tangent[0]
            after = center[-1] + step * tangent[-1]
            center = np.vstack([before, center, after])
            normal = np.vstack([np.repeat(normal[:1], m, 0), normal, np.repeat(normal[-1:], m, 0)])
        self.center = center  # [crop_width, 2] baseline point of every image column (margins included)
        self.normal = normal  # [crop_width, 2] unit normal of every image column
        self.crop_width = self.width + 2 * m
        self.crop_height = self.height + 2 * self.margin_rows

    # Parameters -----------------------------------------------------------------------------------------

    def to_params(self) -> dict[str, Any]:
        """JSON-serializable parameters from which :meth:`from_params` rebuilds the same transform."""
        return {
            "name": TRANSFORM_NAME,
            "version": TRANSFORM_VERSION,
            "baseline": [[round(float(x), 3), round(float(y), 3)] for x, y in self.baseline],
            "top": self.top,
            "height": self.height,
            "baseline_row": self.baseline_row,
            "x_scale": self.x_scale,
            "smoothing_sigma": self.smoothing_sigma,
            "arc_sample_step": self.arc_sample_step,
            "margin_rows": self.margin_rows,
            "margin_columns": self.margin_columns,
        }

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> CurvedLineTransform:
        if params.get("name") != TRANSFORM_NAME or params.get("version") != TRANSFORM_VERSION:
            raise TransformError(f"unsupported transform {params.get('name')!r} v{params.get('version')!r}")
        return cls(
            np.asarray(params["baseline"], dtype=np.float64),
            top=params["top"],
            height=params["height"],
            baseline_row=params["baseline_row"],
            x_scale=params["x_scale"],
            smoothing_sigma=params["smoothing_sigma"],
            arc_sample_step=params["arc_sample_step"],
            margin_rows=params.get("margin_rows", 0),
            margin_columns=params.get("margin_columns", 0),
        )

    # Images ---------------------------------------------------------------------------------------------

    def maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Page coordinates of every image pixel, margins included: ``map_x``, ``map_y`` of shape
        ``[crop_height, crop_width]``."""
        rows = np.arange(self.crop_height, dtype=np.float64) - self.margin_rows
        distance = (rows - self.baseline_row) / self.scale
        page = self.center[None, :, :] + distance[:, None, None] * self.normal[None, :, :]
        return page[..., 0].astype(np.float32), page[..., 1].astype(np.float32)

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Rectified crop ``[crop_height, crop_width, ...]``, margins included. Areas outside the page
        replicate the nearest edge pixel (a constant black border would look like ink)."""
        map_x, map_y = self.maps()
        # The line must touch the page with its plain crop: margins alone would yield a plain crop made
        # only of replicated border pixels.
        rows = slice(self.margin_rows, self.margin_rows + self.height)
        columns = slice(self.margin_columns, self.margin_columns + self.width)
        if self._outside(image, map_x[rows, columns], map_y[rows, columns]):
            raise TransformError("the line lies completely outside the page image")
        x0 = max(0, int(np.floor(map_x.min())) - 1)
        y0 = max(0, int(np.floor(map_y.min())) - 1)
        x1 = min(image.shape[1], int(np.ceil(map_x.max())) + 2)
        y1 = min(image.shape[0], int(np.ceil(map_y.max())) + 2)
        region = image[y0:y1, x0:x1]
        return cv2.remap(
            region, map_x - x0, map_y - y0, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    @staticmethod
    def _outside(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> bool:
        """The rule for a line outside the page: the bounding box of its sampling positions, widened by
        the interpolation footprint, does not intersect the image."""
        x0 = max(0, int(np.floor(map_x.min())) - 1)
        y0 = max(0, int(np.floor(map_y.min())) - 1)
        x1 = min(image.shape[1], int(np.ceil(map_x.max())) + 2)
        y1 = min(image.shape[0], int(np.ceil(map_y.max())) + 2)
        return x1 <= x0 or y1 <= y0

    # Points ---------------------------------------------------------------------------------------------

    def crop_to_page(self, points: np.ndarray) -> np.ndarray:
        """Map ``[N, 2]`` crop points ``(u, v)`` to page points ``(x, y)``."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        columns = np.arange(self.crop_width, dtype=np.float64) - self.margin_columns
        u = points[:, 0]
        center = np.column_stack([np.interp(u, columns, self.center[:, i]) for i in range(2)])
        normal = np.column_stack([np.interp(u, columns, self.normal[:, i]) for i in range(2)])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        distance = (points[:, 1] - self.baseline_row) / self.scale
        result: np.ndarray = center + distance[:, None] * normal
        return result

    def page_to_crop(self, points: np.ndarray, chunk: int = 256) -> np.ndarray:
        """Map ``[N, 2]`` page points to crop points by projecting them onto the resampled baseline.

        Each point is assigned to the nearest baseline segment, so points far from strongly curved lines
        may be ambiguous; for points within the line height this is exact up to the linear
        interpolation between crop columns.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        starts = self.center[:-1]
        segments = self.center[1:] - starts
        lengths2 = np.maximum((segments**2).sum(axis=1), 1e-12)
        result = np.empty_like(points)
        for begin in range(0, len(points), chunk):
            block = points[begin : begin + chunk]
            relative = block[:, None, :] - starts[None, :, :]  # [n, W-1, 2]
            alpha = np.clip((relative * segments[None]).sum(axis=2) / lengths2[None], 0.0, 1.0)
            projected = starts[None] + alpha[..., None] * segments[None]
            nearest = np.argmin(((projected - block[:, None, :]) ** 2).sum(axis=2), axis=1)
            rows = np.arange(len(block))
            a = alpha[rows, nearest]
            normal = (1 - a)[:, None] * self.normal[nearest] + a[:, None] * self.normal[nearest + 1]
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
            distance = ((block - projected[rows, nearest]) * normal).sum(axis=1)
            result[begin : begin + chunk, 0] = nearest + a - self.margin_columns
            result[begin : begin + chunk, 1] = self.baseline_row + distance * self.scale
        return result
