"""Known-answer and invariance tests for predictive metrics."""

from __future__ import annotations

import numpy as np
import pytest

from molaris_core.errors import ComputeError
from molaris_eval import (
    applicability_domain,
    classification_metrics,
    regression_metrics,
)


def test_regression_perfect() -> None:
    m = regression_metrics([1, 2, 3, 4], [1, 2, 3, 4])
    assert m.rmse == 0.0
    assert m.mae == 0.0
    assert m.r2 == 1.0
    assert m.pearson == pytest.approx(1.0)
    assert m.spearman == pytest.approx(1.0)


def test_regression_known_answer() -> None:
    m = regression_metrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    assert m.rmse == pytest.approx(np.sqrt((1 + 0 + 1) / 3))
    assert m.mae == pytest.approx(2 / 3)


def test_regression_is_reorder_invariant() -> None:
    a = regression_metrics([1, 2, 3, 4], [1.1, 2.2, 2.9, 4.2])
    b = regression_metrics([4, 3, 2, 1], [4.2, 2.9, 2.2, 1.1])
    assert a.rmse == pytest.approx(b.rmse)
    assert a.r2 == pytest.approx(b.r2)


def test_regression_rejects_mismatch() -> None:
    with pytest.raises(ComputeError):
        regression_metrics([1, 2], [1, 2, 3])
    with pytest.raises(ComputeError):
        regression_metrics([], [])


def test_spearman_captures_monotonic_nonlinear() -> None:
    x = [1.0, 2.0, 3.0, 4.0]
    y = [1.0, 4.0, 9.0, 16.0]  # monotonic but nonlinear
    m = regression_metrics(x, y)
    assert m.spearman == pytest.approx(1.0)
    assert m.pearson < 1.0


def test_classification_perfect_separation() -> None:
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m.accuracy == 1.0
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.f1 == 1.0
    assert m.roc_auc == pytest.approx(1.0)


def test_classification_single_class_auc_is_chance() -> None:
    m = classification_metrics([1, 1, 1], [0.6, 0.7, 0.8])
    assert m.roc_auc == 0.5


def test_applicability_domain_scores_similarity() -> None:
    train = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=float)
    query = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=float)
    scores = applicability_domain(train, query, k=1)
    assert scores[0] == pytest.approx(1.0)  # identical to a train point
    assert scores[0] > scores[1]


def test_applicability_domain_shape_guard() -> None:
    with pytest.raises(ComputeError):
        applicability_domain(np.zeros((2, 3)), np.zeros((2, 4)))
