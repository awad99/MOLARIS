"""molaris-tracking — reproducible runs, lineage, and a model registry (N-3/N-5).

``start_run`` opens a :class:`Run` that captures params/metrics/artifacts/lineage
against a frozen config snapshot; :class:`Registry` versions models and gates
promotion to research use behind an *injected* :class:`PromotionGate`, so the
promotion policy (in ``molaris-eval``) never forces an upward package dependency.
"""

from __future__ import annotations

from molaris_tracking.backends import FileBackend, TrackingBackend
from molaris_tracking.records import (
    GateResult,
    ModelCard,
    RegisteredModel,
    RunRecord,
    RunStatus,
    Stage,
)
from molaris_tracking.registry import PromotionGate, Registry
from molaris_tracking.runs import Run, start_run

__version__ = "0.1.0"

__all__ = [
    "FileBackend",
    "GateResult",
    "ModelCard",
    "PromotionGate",
    "RegisteredModel",
    "Registry",
    "Run",
    "RunRecord",
    "RunStatus",
    "Stage",
    "TrackingBackend",
    "__version__",
    "start_run",
]
