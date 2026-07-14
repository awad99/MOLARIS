"""Predictive metrics for regression and classification.

Metrics are computed from plain arrays and are order-invariant (a permutation of
the same paired values yields the same result), so they can be unit-tested with
hand-computed known answers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from molaris_core.errors import ComputeError

__all__ = [
    "ClassificationMetrics",
    "RegressionMetrics",
    "applicability_domain",
    "classification_metrics",
    "regression_metrics",
]


def _as_1d(values: NDArray[np.float64] | list[float]) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    rmse: float
    mae: float
    r2: float
    pearson: float
    spearman: float

    def as_dict(self) -> dict[str, float]:
        return {
            "rmse": self.rmse,
            "mae": self.mae,
            "r2": self.r2,
            "pearson": self.pearson,
            "spearman": self.spearman,
        }


def regression_metrics(
    y_true: NDArray[np.float64] | list[float], y_pred: NDArray[np.float64] | list[float]
) -> RegressionMetrics:
    """RMSE, MAE, R², Pearson r, and Spearman ρ."""
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    if yt.shape != yp.shape or yt.size == 0:
        raise ComputeError(
            "regression_metrics needs equal, non-empty arrays",
            context={"n_true": yt.size, "n_pred": yp.size},
        )
    residuals = yp - yt
    rmse = float(np.sqrt(np.mean(residuals**2)))
    mae = float(np.mean(np.abs(residuals)))
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    pearson = _safe_corr(yt, yp)
    spearman = _safe_corr(_rankdata(yt), _rankdata(yp))
    return RegressionMetrics(rmse=rmse, mae=mae, r2=r2, pearson=pearson, spearman=spearman)


def _safe_corr(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _rankdata(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Average ranks (ties shared), matching scipy.stats.rankdata semantics."""
    order = a.argsort()
    ranks = np.empty(a.size, dtype=np.float64)
    ranks[order] = np.arange(1, a.size + 1, dtype=np.float64)
    # Resolve ties to their average rank.
    _, inverse, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size)
    np.add.at(sums, inverse, ranks)
    return (sums / counts)[inverse]


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float

    def as_dict(self) -> dict[str, float]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
        }


def classification_metrics(
    y_true: NDArray[np.float64] | list[float],
    y_prob: NDArray[np.float64] | list[float],
    *,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """Accuracy/precision/recall/F1 at ``threshold`` plus ROC-AUC from scores."""
    yt = _as_1d(y_true)
    yp = _as_1d(y_prob)
    if yt.shape != yp.shape or yt.size == 0:
        raise ComputeError("classification_metrics needs equal, non-empty arrays")
    pred = (yp >= threshold).astype(np.float64)
    tp = float(np.sum((pred == 1) & (yt == 1)))
    fp = float(np.sum((pred == 1) & (yt == 0)))
    fn = float(np.sum((pred == 0) & (yt == 1)))
    accuracy = float(np.mean(pred == yt))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    roc_auc = _roc_auc(yt, yp)
    return ClassificationMetrics(accuracy, precision, recall, f1, roc_auc)


def _roc_auc(y_true: NDArray[np.float64], y_score: NDArray[np.float64]) -> float:
    # AUC is undefined with a single class present; report 0.5 (chance).
    if len(np.unique(y_true)) < 2:
        return 0.5
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, y_score))


def applicability_domain(
    train_features: NDArray[np.float64], query_features: NDArray[np.float64], *, k: int = 5
) -> NDArray[np.float64]:
    """In-domain score in ``[0, 1]`` from mean Tanimoto to the ``k`` nearest train points.

    Higher means the query looks more like the training distribution. Works on
    binary fingerprint matrices; larger similarity ⇒ more in-domain.
    """
    train = np.asarray(train_features, dtype=np.float64)
    query = np.asarray(query_features, dtype=np.float64)
    if train.ndim != 2 or query.ndim != 2 or train.shape[1] != query.shape[1]:
        raise ComputeError("applicability_domain needs 2D feature matrices of equal width")
    k = max(1, min(k, train.shape[0]))
    scores = np.empty(query.shape[0], dtype=np.float64)
    train_norm = train.sum(axis=1)
    for i in range(query.shape[0]):
        q = query[i]
        inter = train @ q
        union = train_norm + q.sum() - inter
        tanimoto = np.where(union > 0, inter / np.where(union == 0, 1, union), 0.0)
        top = np.sort(tanimoto)[-k:]
        scores[i] = float(top.mean())
    return scores
