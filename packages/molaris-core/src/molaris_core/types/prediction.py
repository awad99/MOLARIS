"""The uncertainty-bearing ``Prediction`` type.

This enforces normative requirement **N-2**: *every quantitative prediction
carries uncertainty*. It is structurally impossible to construct a
``Prediction`` without both a value **and** a finite, non-negative uncertainty,
plus an *explicit* calibration reference. There is no bare-scalar escape hatch —
that is the entire point of the type.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Generic, TypeVar

from molaris_core.errors import ValidationError

__all__ = ["UNCALIBRATED", "Prediction"]

T = TypeVar("T")

#: Explicit sentinel for a prediction whose uncertainty has not been calibrated.
#: Callers must pass *something*; this makes "uncalibrated" a deliberate choice
#: rather than a forgotten field.
UNCALIBRATED = "uncalibrated"


@dataclass(frozen=True, slots=True)
class Prediction(Generic[T]):
    """A model output paired with mandatory uncertainty.

    Attributes:
        value: the predicted value (scalar, vector, label, ...).
        uncertainty: a finite, non-negative magnitude (e.g. 1-sigma / stddev).
        calibration_ref: explicit reference to how ``uncertainty`` was
            calibrated. Use :data:`UNCALIBRATED` to state "not calibrated"
            deliberately — it can never be omitted.
        applicability: optional applicability-domain score in ``[0, 1]``
            (in-domain confidence); ``None`` means "not assessed here".
        extra: optional immutable metadata (model ref, method, ...). Excluded
            from equality/hash (it is annotation, not identity).
    """

    value: T
    uncertainty: float
    calibration_ref: str
    applicability: float | None = None
    extra: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        u = self.uncertainty
        if isinstance(u, bool) or not isinstance(u, (int, float)):
            raise ValidationError("uncertainty must be a real number", context={"uncertainty": u})
        if not math.isfinite(u):
            raise ValidationError("uncertainty must be finite", context={"uncertainty": u})
        if u < 0:
            raise ValidationError("uncertainty must be >= 0", context={"uncertainty": u})

        if not isinstance(self.calibration_ref, str) or not self.calibration_ref.strip():
            raise ValidationError(
                "calibration_ref must be a non-empty string "
                f"(use {UNCALIBRATED!r} to state it explicitly)"
            )

        a = self.applicability
        if a is not None:
            if isinstance(a, bool) or not isinstance(a, (int, float)):
                raise ValidationError(
                    "applicability must be a real number in [0, 1] or None",
                    context={"applicability": a},
                )
            if not math.isfinite(a) or not (0.0 <= a <= 1.0):
                raise ValidationError(
                    "applicability must be in [0, 1]", context={"applicability": a}
                )

        # Freeze extra into a read-only mapping so a Prediction is truly immutable.
        object.__setattr__(self, "extra", MappingProxyType(dict(self.extra)))

    @property
    def is_calibrated(self) -> bool:
        """True unless the calibration reference is the explicit uncalibrated sentinel."""
        return self.calibration_ref != UNCALIBRATED

    def with_applicability(self, applicability: float) -> Prediction[T]:
        """Return a copy with the applicability-domain score set."""
        return Prediction(
            value=self.value,
            uncertainty=self.uncertainty,
            calibration_ref=self.calibration_ref,
            applicability=applicability,
            extra=dict(self.extra),
        )

    def as_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict (``value`` is passed through unchanged)."""
        return {
            "value": self.value,
            "uncertainty": self.uncertainty,
            "calibration_ref": self.calibration_ref,
            "applicability": self.applicability,
            "extra": dict(self.extra),
        }
