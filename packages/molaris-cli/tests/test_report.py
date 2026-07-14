"""Tests for report rendering and its mandatory disclaimer."""

from __future__ import annotations

import pytest

from molaris_chem import standardize
from molaris_cli.report import ReportContext, build_html_report, build_markdown_report
from molaris_core.errors import SafetyPolicyError
from molaris_core.types import UNCALIBRATED, Prediction
from molaris_generate import CandidateMolecule


def _candidate(caveat: str = "Research use only. Not a medical device.") -> CandidateMolecule:
    return CandidateMolecule(
        molecule=standardize("CC(=O)Oc1ccccc1C(=O)O"),
        score=1.23,
        prediction=Prediction(value=5.0, uncertainty=0.4, calibration_ref=UNCALIBRATED),
        score_breakdown={"total": 1.23},
        caveat=caveat,
    )


def _context() -> ReportContext:
    return ReportContext(
        dataset_hash="abc123",
        model_name="fingerprint-mlp",
        model_version=1,
        seed=0,
        metrics={"rmse": 0.5},
    )


def test_markdown_has_disclaimer_and_uncertainty() -> None:
    md = build_markdown_report([_candidate()], _context())
    assert "§19.7" in md
    assert "NOT a medical device" in md
    assert "± 0.400" in md
    assert "`abc123`" in md


def test_markdown_refuses_missing_caveat() -> None:
    # The constructor guards the caveat, so blank one on a frozen instance to
    # prove the report renderer independently refuses it.
    candidate = _candidate()
    object.__setattr__(candidate, "caveat", "   ")
    with pytest.raises(SafetyPolicyError):
        build_markdown_report([candidate], _context())


def test_html_report_is_self_contained() -> None:
    html = build_html_report([_candidate()], _context())
    assert html.startswith("<!doctype html>")
    assert "Disclaimer" in html
    assert "fingerprint-mlp" in html


def test_empty_candidate_list_still_renders_disclaimer() -> None:
    md = build_markdown_report([], _context())
    assert "§19.7" in md
