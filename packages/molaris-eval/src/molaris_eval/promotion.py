"""The promotion gate (N-5) — injected into ``tracking.Registry.promote``.

The gate encodes the platform policy for reaching ``production_research``:
calibration must be acceptable, no train/test leakage may have been detected, and
a model card (with its non-medical caveat) must be present. The gate reads these
signals from the :class:`RegisteredModel` the training pipeline recorded, so the
*policy* lives here in ``eval`` while ``tracking`` stays unaware of it — the gate
is passed in, never imported (keeping the package DAG acyclic).
"""

from __future__ import annotations

from dataclasses import dataclass

from molaris_tracking import GateResult, RegisteredModel, Stage

__all__ = ["PromotionCriteria", "ResearchPromotionGate", "gate_metrics"]


@dataclass(frozen=True, slots=True)
class PromotionCriteria:
    """Thresholds the promotion gate enforces."""

    max_calibration_error: float = 0.15
    require_no_leakage: bool = True
    require_model_card: bool = True


def gate_metrics(*, calibration_error: float, leakage_clean: bool) -> dict[str, float]:
    """Build the metrics the gate inspects — record these at ``register`` time."""
    return {
        "calibration_error": float(calibration_error),
        "leakage_clean": 1.0 if leakage_clean else 0.0,
    }


class ResearchPromotionGate:
    """A :class:`~molaris_tracking.PromotionGate` for ``production_research``."""

    def __init__(self, criteria: PromotionCriteria | None = None) -> None:
        self.criteria = criteria or PromotionCriteria()

    def __call__(self, model: RegisteredModel, target_stage: Stage) -> GateResult:
        # Only research promotion is gated; lower stages pass through.
        if target_stage != "production_research":
            return GateResult(passed=True)

        reasons: list[str] = []
        if self.criteria.require_model_card and not model.model_card.caveat.strip():
            reasons.append("model card is missing its non-medical-claims caveat")

        ce = model.metrics.get("calibration_error")
        if ce is None:
            reasons.append("no calibration_error recorded for this model")
        elif ce > self.criteria.max_calibration_error:
            reasons.append(
                f"calibration_error {ce:.3f} exceeds max {self.criteria.max_calibration_error:.3f}"
            )

        if self.criteria.require_no_leakage and model.metrics.get("leakage_clean", 0.0) < 1.0:
            reasons.append("train/test leakage was not verified clean")

        return GateResult(passed=not reasons, reasons=tuple(reasons))
