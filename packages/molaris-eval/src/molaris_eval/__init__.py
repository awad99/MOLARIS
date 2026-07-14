"""molaris-eval — predictive/generative metrics, calibration, and promotion gate.

Predictive metrics + calibration guard R2 (miscalibrated uncertainty); generative
metrics summarize a candidate set; the :class:`ResearchPromotionGate` is injected
into ``tracking.Registry.promote`` to enforce the N-5 promotion policy.
"""

from __future__ import annotations

from molaris_eval.calibration import (
    CalibrationBin,
    CalibrationReport,
    classification_calibration,
    regression_calibration,
)
from molaris_eval.generative import (
    GenerativeMetrics,
    generative_report,
    internal_diversity,
    kl_divergence_descriptors,
    novelty,
    scaffold_diversity,
    uniqueness,
    validity,
)
from molaris_eval.predictive import (
    ClassificationMetrics,
    RegressionMetrics,
    applicability_domain,
    classification_metrics,
    regression_metrics,
)
from molaris_eval.promotion import PromotionCriteria, ResearchPromotionGate, gate_metrics

__version__ = "0.1.0"

__all__ = [
    "CalibrationBin",
    "CalibrationReport",
    "ClassificationMetrics",
    "GenerativeMetrics",
    "PromotionCriteria",
    "RegressionMetrics",
    "ResearchPromotionGate",
    "__version__",
    "applicability_domain",
    "classification_calibration",
    "classification_metrics",
    "gate_metrics",
    "generative_report",
    "internal_diversity",
    "kl_divergence_descriptors",
    "novelty",
    "regression_calibration",
    "regression_metrics",
    "scaffold_diversity",
    "uniqueness",
    "validity",
]
