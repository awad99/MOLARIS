"""Composable scoring: a weighted sum over predictor + drug-likeness terms.

The score trades off predicted activity against its *uncertainty* (penalizing
confident-looking-but-uncertain predictions), drug-likeness (QED), and synthetic
difficulty (SA). Each term is reported in a breakdown so a candidate's ranking is
explainable rather than a black box.
"""

from __future__ import annotations

from dataclasses import dataclass

from molaris_chem import Molecule, qed, sa_score
from molaris_core.types import Prediction
from molaris_models import Model

__all__ = ["ScoreWeights", "ScoringFunction"]


@dataclass(frozen=True, slots=True)
class ScoreWeights:
    """Weights for the composite objective."""

    activity: float = 1.0
    uncertainty_penalty: float = 0.2
    qed: float = 1.0
    sa_penalty: float = 0.1


class ScoringFunction:
    """Score a molecule with a trained predictor plus drug-likeness terms."""

    def __init__(
        self,
        predictor: Model,
        *,
        weights: ScoreWeights | None = None,
        maximize_activity: bool = True,
    ) -> None:
        self._predictor = predictor
        self._weights = weights or ScoreWeights()
        self._sign = 1.0 if maximize_activity else -1.0

    def predict(self, molecule: Molecule) -> Prediction[float]:
        return self._predictor.predict_molecules([molecule])[0]

    def score(self, molecule: Molecule) -> tuple[float, dict[str, float]]:
        """Return (total score, per-term breakdown)."""
        prediction = self.predict(molecule)
        w = self._weights
        activity_term = w.activity * self._sign * prediction.value
        uncertainty_term = -w.uncertainty_penalty * prediction.uncertainty
        qed_term = w.qed * qed(molecule)
        sa_term = -w.sa_penalty * sa_score(molecule)
        total = activity_term + uncertainty_term + qed_term + sa_term
        breakdown = {
            "activity": float(activity_term),
            "uncertainty": float(uncertainty_term),
            "qed": float(qed_term),
            "sa": float(sa_term),
            "total": float(total),
        }
        return float(total), breakdown

    def objective(self, molecule: Molecule) -> float:
        """Scalar objective for the optimizer (total score only)."""
        return self.score(molecule)[0]

    def evaluate(self, molecule: Molecule) -> tuple[float, dict[str, float], Prediction[float]]:
        """Score a molecule and also return the underlying prediction (one predict call)."""
        prediction = self.predict(molecule)
        w = self._weights
        activity_term = w.activity * self._sign * prediction.value
        uncertainty_term = -w.uncertainty_penalty * prediction.uncertainty
        qed_term = w.qed * qed(molecule)
        sa_term = -w.sa_penalty * sa_score(molecule)
        total = float(activity_term + uncertainty_term + qed_term + sa_term)
        breakdown = {
            "activity": float(activity_term),
            "uncertainty": float(uncertainty_term),
            "qed": float(qed_term),
            "sa": float(sa_term),
            "total": total,
        }
        return total, breakdown, prediction
