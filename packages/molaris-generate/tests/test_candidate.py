"""Tests for the CandidateMolecule invariants (N-2, N-7)."""

from __future__ import annotations

import pytest

from molaris_chem import standardize
from molaris_core.errors import SafetyPolicyError, ValidationError
from molaris_core.types import UNCALIBRATED, Prediction
from molaris_generate import CAVEAT, CandidateMolecule


def _pred() -> Prediction[float]:
    return Prediction(value=1.5, uncertainty=0.3, calibration_ref=UNCALIBRATED)


def test_candidate_carries_uncertainty_and_caveat() -> None:
    cand = CandidateMolecule(molecule=standardize("CCO"), score=1.0, prediction=_pred())
    assert cand.uncertainty == 0.3
    assert cand.caveat == CAVEAT
    assert "Not a medical device".lower() in cand.caveat.lower()


def test_candidate_requires_prediction() -> None:
    with pytest.raises(ValidationError):
        CandidateMolecule(molecule=standardize("CCO"), score=1.0, prediction=None)  # type: ignore[arg-type]


def test_candidate_rejects_empty_caveat() -> None:
    with pytest.raises(SafetyPolicyError):
        CandidateMolecule(molecule=standardize("CCO"), score=1.0, prediction=_pred(), caveat="  ")


def test_candidate_to_dict_has_disclaimer_and_uncertainty() -> None:
    cand = CandidateMolecule(
        molecule=standardize("CCO"),
        score=2.0,
        prediction=_pred(),
        score_breakdown={"total": 2.0},
    )
    d = cand.to_dict()
    assert d["uncertainty"] == 0.3
    assert d["caveat"] == CAVEAT
    assert "inchikey" in d and "scaffold" in d
