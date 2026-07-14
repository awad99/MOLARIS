"""Tests for the scoring function and hard filter chain."""

from __future__ import annotations

from molaris_chem import PropertyRange, standardize
from molaris_generate import FilterChain, ScoreWeights, ScoringFunction
from molaris_models import DeepEnsemblePredictor


def test_score_breakdown_terms(predictor: DeepEnsemblePredictor) -> None:
    scorer = ScoringFunction(predictor)
    total, breakdown = scorer.score(standardize("CCO"))
    assert set(breakdown) == {"activity", "uncertainty", "qed", "sa", "total"}
    assert breakdown["total"] == total
    # Uncertainty and SA are penalties (<= 0); QED is a positive contribution.
    assert breakdown["uncertainty"] <= 0
    assert breakdown["sa"] <= 0
    assert breakdown["qed"] >= 0


def test_evaluate_returns_prediction(predictor: DeepEnsemblePredictor) -> None:
    scorer = ScoringFunction(predictor)
    total, breakdown, prediction = scorer.evaluate(standardize("c1ccccc1"))
    assert prediction.uncertainty >= 0
    assert breakdown["total"] == total


def test_maximize_vs_minimize_flip_sign(predictor: DeepEnsemblePredictor) -> None:
    mol = standardize("CCO")
    hi = ScoringFunction(
        predictor,
        weights=ScoreWeights(qed=0, sa_penalty=0, uncertainty_penalty=0),
        maximize_activity=True,
    ).score(mol)[0]
    lo = ScoringFunction(
        predictor,
        weights=ScoreWeights(qed=0, sa_penalty=0, uncertainty_penalty=0),
        maximize_activity=False,
    ).score(mol)[0]
    assert hi == -lo


def test_filter_chain_passes_clean_molecule() -> None:
    chain = FilterChain()
    outcome = chain.check(standardize("Cn1cnc2c1c(=O)n(C)c(=O)n2C"))  # caffeine
    assert outcome.passed
    assert outcome.failures == ()


def test_filter_chain_flags_brenk_alert() -> None:
    outcome = FilterChain(use_pains=False).check(standardize("Oc1ccccc1O"))  # catechol
    assert not outcome.passed
    assert any("Brenk" in f for f in outcome.failures)


def test_filter_chain_enforces_property_range() -> None:
    tight = FilterChain(
        use_pains=False, use_brenk=False, property_range=PropertyRange(min_mw=1000.0, max_mw=2000.0)
    )
    outcome = tight.check(standardize("Cn1cnc2c1c(=O)n(C)c(=O)n2C"))
    assert not outcome.passed
    assert any("property" in f for f in outcome.failures)
