"""Smooth random 1-D fields for geometric line augmentation (ported from michal-hradis/line_refinement).

* :func:`mean_reverting_walk`: a slowly wandering field with occasional larger steps (an AR(1) process
  with Student-t innovations), used for the vertical shift of a line along its length;
* :func:`hierarchical_noise`: Perlin-like noise summed over octaves, used for the local horizontal speed.

Both return ``float64`` arrays of the requested length with zero mean and approximately the requested
RMS, softly limited by ``tanh``.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter


def soft_limit(values: np.ndarray, limit: float) -> np.ndarray:
    """Smoothly limit a zero-centred field to ``(-limit, limit)``; ``limit <= 0`` gives zeros."""
    if limit <= 0:
        return np.zeros_like(values)
    return np.asarray(limit * np.tanh(values / limit))


def mean_reverting_walk(
    length: int,
    rng: np.random.Generator,
    rms: float,
    correlation_length: float,
    limit: float,
    tail_df: float = 4.0,
) -> np.ndarray:
    """``x[n] = rho * x[n-1] + e[n]`` with Student-t innovations ``e`` (``tail_df`` > 2 degrees of
    freedom) and ``rho = exp(-1 / correlation_length)``, after a warm-up of five correlation lengths."""
    if length <= 0:
        raise ValueError("length must be positive")
    if rms <= 0:
        return np.zeros(length)
    if tail_df <= 2:
        raise ValueError("tail_df must be > 2")
    correlation_length = max(float(correlation_length), 1.0)
    rho = np.exp(-1.0 / correlation_length)
    scale = rms * np.sqrt(1.0 - rho * rho) / np.sqrt(tail_df / (tail_df - 2.0))
    warmup = max(32, int(np.ceil(5.0 * correlation_length)))
    innovations = rng.standard_t(tail_df, size=length + warmup) * scale
    field = np.asarray(lfilter([1.0], [1.0, -rho], innovations))[warmup:]
    return soft_limit(field - field.mean(), limit)


def hierarchical_noise(
    length: int,
    rng: np.random.Generator,
    rms: float,
    base_period: float,
    limit: float,
    octaves: int = 4,
    persistence: float = 0.7,
) -> np.ndarray:
    """Random values at knots ``base_period / 2**k`` apart (k < ``octaves``), linearly interpolated and
    summed with weights ``persistence**k``, then scaled to ``rms``."""
    if length <= 0:
        raise ValueError("length must be positive")
    if rms <= 0:
        return np.zeros(length)
    if octaves < 1 or persistence <= 0:
        raise ValueError("octaves must be >= 1 and persistence positive")
    x = np.arange(length, dtype=np.float64)
    field = np.zeros(length)
    weight = 1.0
    for octave in range(octaves):
        period = max(base_period / 2.0**octave, 2.0)
        knots = np.arange(-period, length - 1 + 1.5 * period, period)
        field += weight * np.interp(x, knots, rng.normal(size=len(knots)))
        weight *= persistence
    field -= field.mean()
    current = float(np.sqrt(np.mean(field * field)))
    field = field * (rms / current) if current > 1e-12 else np.zeros(length)
    return soft_limit(field, limit)


def log_uniform(rng: np.random.Generator, maximum: float) -> float:
    """A factor drawn log-uniformly from ``[1 / maximum, maximum]`` (``maximum >= 1``)."""
    if maximum < 1:
        raise ValueError("maximum must be >= 1")
    if maximum == 1:
        return 1.0
    bound = np.log(maximum)
    return float(np.exp(rng.uniform(-bound, bound)))
