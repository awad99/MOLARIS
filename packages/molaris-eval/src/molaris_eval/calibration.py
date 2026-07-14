"""Uncertainty calibration — the R2 guard against miscalibrated confidence.

Two flavors:

- **regression**: does a predicted Gaussian interval cover the truth at its
  nominal rate? We compare expected vs observed coverage across confidence
  levels; the mean absolute gap is the calibration error.
- **classification**: standard binned Expected Calibration Error (ECE) — average
  |confidence − accuracy| over probability bins.

Both return a :class:`CalibrationReport` whose ``calibration_error`` feeds the
promotion gate (N-5).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from molaris_core.errors import ComputeError

__all__ = [
    "CalibrationBin",
    "CalibrationReport",
    "classification_calibration",
    "regression_calibration",
]


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """One point of a reliability curve."""

    expected: float
    observed: float
    count: int


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Calibration error + the reliability curve that produced it."""

    calibration_error: float
    bins: tuple[CalibrationBin, ...]
    kind: str

    @property
    def is_calibrated(self) -> bool:
        """A pragmatic threshold used by the promotion gate default."""
        return self.calibration_error <= 0.15


def regression_calibration(
    y_true: NDArray[np.float64] | list[float],
    mean: NDArray[np.float64] | list[float],
    std: NDArray[np.float64] | list[float],
    *,
    n_levels: int = 10,
) -> CalibrationReport:
    """Coverage-based calibration for Gaussian predictive intervals."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    mu = np.asarray(mean, dtype=np.float64).ravel()
    sd = np.asarray(std, dtype=np.float64).ravel()
    if not (yt.shape == mu.shape == sd.shape) or yt.size == 0:
        raise ComputeError("regression_calibration needs equal, non-empty arrays")
    from scipy.stats import norm

    # Guard against zero-width intervals (degenerate uncertainty).
    safe_sd = np.where(sd <= 0, 1e-9, sd)
    z = np.abs(yt - mu) / safe_sd
    levels = np.linspace(0.1, 0.9, n_levels)
    bins: list[CalibrationBin] = []
    gaps: list[float] = []
    for p in levels:
        half_width = norm.ppf(0.5 + p / 2.0)  # two-sided interval of mass p
        observed = float(np.mean(z <= half_width))
        bins.append(CalibrationBin(expected=float(p), observed=observed, count=int(yt.size)))
        gaps.append(abs(observed - p))
    return CalibrationReport(
        calibration_error=float(np.mean(gaps)), bins=tuple(bins), kind="regression"
    )


def classification_calibration(
    probabilities: NDArray[np.float64] | list[float],
    labels: NDArray[np.float64] | list[float],
    *,
    n_bins: int = 10,
) -> CalibrationReport:
    """Binned Expected Calibration Error for probabilistic classifiers."""
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if p.shape != y.shape or p.size == 0:
        raise ComputeError("classification_calibration needs equal, non-empty arrays")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []
    ece = 0.0
    n = p.size
    for lo, hi in itertools.pairwise(edges):
        # Include the right edge in the final bin.
        mask = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        confidence = float(np.mean(p[mask]))
        accuracy = float(np.mean(y[mask]))
        bins.append(CalibrationBin(expected=confidence, observed=accuracy, count=count))
        ece += (count / n) * abs(confidence - accuracy)
    return CalibrationReport(calibration_error=float(ece), bins=tuple(bins), kind="classification")
