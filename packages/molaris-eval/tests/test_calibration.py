"""Calibration tests on synthetic well- and mis-calibrated inputs (R2 guard)."""

from __future__ import annotations

import numpy as np
import pytest

from molaris_core.errors import ComputeError
from molaris_eval import classification_calibration, regression_calibration


def test_well_calibrated_regression_has_low_error() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    mean = np.zeros(n)
    std = np.ones(n)
    y = rng.normal(0.0, 1.0, size=n)  # truth truly ~ N(mean, std)
    report = regression_calibration(y, mean, std)
    assert report.calibration_error < 0.05
    assert report.is_calibrated


def test_overconfident_regression_has_high_error() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    mean = np.zeros(n)
    std = np.full(n, 0.2)  # claims far more confidence than warranted
    y = rng.normal(0.0, 1.0, size=n)
    report = regression_calibration(y, mean, std)
    assert report.calibration_error > 0.2
    assert not report.is_calibrated


def test_regression_calibration_reports_bins() -> None:
    report = regression_calibration([0.0, 0.1], [0.0, 0.0], [1.0, 1.0], n_levels=5)
    assert len(report.bins) == 5
    assert all(0.0 <= b.observed <= 1.0 for b in report.bins)


def test_classification_ece_known_answer() -> None:
    # Two full bins: conf .2 acc 0, conf .8 acc 1 → |.2-0| and |.8-1| each weight .5
    report = classification_calibration([0.2, 0.2, 0.8, 0.8], [0, 0, 1, 1], n_bins=10)
    assert report.calibration_error == pytest.approx(0.5 * 0.2 + 0.5 * 0.2)


def test_classification_calibration_empty_raises() -> None:
    with pytest.raises(ComputeError):
        classification_calibration([], [])


def test_regression_calibration_mismatch_raises() -> None:
    with pytest.raises(ComputeError):
        regression_calibration([1.0], [0.0, 0.0], [1.0, 1.0])
