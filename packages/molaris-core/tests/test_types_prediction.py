"""Tests for the uncertainty-bearing Prediction type (N-2)."""

from __future__ import annotations

import math

import pytest

from molaris_core.errors import ValidationError
from molaris_core.types.prediction import UNCALIBRATED, Prediction


def _pred(**kw: object) -> Prediction[float]:
    base: dict[str, object] = {"value": 1.0, "uncertainty": 0.1, "calibration_ref": "isotonic-v1"}
    base.update(kw)
    return Prediction(**base)  # type: ignore[arg-type]


def test_valid_prediction() -> None:
    p = _pred()
    assert p.value == 1.0
    assert p.uncertainty == 0.1
    assert p.is_calibrated is True


def test_uncalibrated_sentinel() -> None:
    p = _pred(calibration_ref=UNCALIBRATED)
    assert p.is_calibrated is False


@pytest.mark.parametrize("bad", [-0.001, math.nan, math.inf, -math.inf])
def test_uncertainty_must_be_finite_nonnegative(bad: float) -> None:
    with pytest.raises(ValidationError):
        _pred(uncertainty=bad)


def test_uncertainty_bool_rejected() -> None:
    with pytest.raises(ValidationError):
        _pred(uncertainty=True)


def test_uncertainty_non_number_rejected() -> None:
    with pytest.raises(ValidationError):
        _pred(uncertainty="0.1")


@pytest.mark.parametrize("bad", ["", "   "])
def test_calibration_ref_required(bad: str) -> None:
    with pytest.raises(ValidationError):
        _pred(calibration_ref=bad)


def test_calibration_ref_non_string_rejected() -> None:
    with pytest.raises(ValidationError):
        _pred(calibration_ref=None)


def test_zero_uncertainty_allowed() -> None:
    assert _pred(uncertainty=0.0).uncertainty == 0.0


@pytest.mark.parametrize("good", [0.0, 0.5, 1.0, None])
def test_applicability_valid(good: float | None) -> None:
    assert _pred(applicability=good).applicability == good


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nan, True])
def test_applicability_invalid(bad: object) -> None:
    with pytest.raises(ValidationError):
        _pred(applicability=bad)


def test_extra_is_immutable() -> None:
    p = _pred(extra={"model": "mlp"})
    assert p.extra["model"] == "mlp"
    with pytest.raises(TypeError):
        p.extra["model"] = "other"  # type: ignore[index]


def test_extra_excluded_from_equality() -> None:
    assert _pred(extra={"a": 1}) == _pred(extra={"b": 2})


def test_frozen_cannot_reassign() -> None:
    p = _pred()
    with pytest.raises(AttributeError):
        p.value = 2.0  # type: ignore[misc]


def test_with_applicability_returns_copy() -> None:
    p = _pred()
    q = p.with_applicability(0.8)
    assert p.applicability is None
    assert q.applicability == 0.8
    assert q.value == p.value


def test_as_dict_roundtrip_fields() -> None:
    d = _pred(applicability=0.9, extra={"k": "v"}).as_dict()
    assert d == {
        "value": 1.0,
        "uncertainty": 0.1,
        "calibration_ref": "isotonic-v1",
        "applicability": 0.9,
        "extra": {"k": "v"},
    }


def test_generic_over_value_type() -> None:
    labelled: Prediction[str] = Prediction(
        value="active", uncertainty=0.2, calibration_ref=UNCALIBRATED
    )
    assert labelled.value == "active"
