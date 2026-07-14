"""Backend-specific tests for the SmilesTransformer (beyond the conformance suite)."""

from __future__ import annotations

import pytest

from molaris_chem import standardize
from molaris_core.errors import ComputeError
from molaris_models import SmilesTransformer, Task


def _mols() -> list:
    return [standardize(s) for s in ["CCO", "c1ccccc1", "CC(=O)O", "c1ccncc1"]]


def _small(**kw: object) -> SmilesTransformer:
    base = {"max_len": 48, "d_model": 32, "n_layers": 1, "n_heads": 2, "seed": 0}
    base.update(kw)
    return SmilesTransformer(**base)  # type: ignore[arg-type]


def test_predictions_have_uncertainty() -> None:
    preds = _small(mc_dropout_samples=6).predict_molecules(_mols())
    assert len(preds) == 4
    assert all(p.uncertainty >= 0 for p in preds)


def test_mc_dropout_is_deterministic_across_calls() -> None:
    model = _small(mc_dropout_samples=8, dropout=0.3)
    a = [p.value for p in model.predict_molecules(_mols())]
    b = [p.value for p in model.predict_molecules(_mols())]
    assert a == pytest.approx(b)  # seeded MC-dropout ⇒ reproducible


def test_mc_dropout_produces_spread() -> None:
    preds = _small(mc_dropout_samples=16, dropout=0.4).predict_molecules(_mols())
    assert any(p.uncertainty > 0 for p in preds)


def test_classification_outputs_probabilities() -> None:
    preds = _small(task=Task.CLASSIFICATION, mc_dropout_samples=4).predict_molecules(_mols())
    assert all(0.0 <= p.value <= 1.0 for p in preds)


def test_gradient_checkpointing_builds() -> None:
    model = _small(gradient_checkpointing=True)
    assert model.metadata.extra["gradient_checkpointing"] is True


def test_rejects_bad_head_config() -> None:
    with pytest.raises(ComputeError):
        SmilesTransformer(d_model=30, n_heads=4)  # not divisible


def test_requires_token_batch() -> None:
    from molaris_models import FingerprintFeaturizer

    model = _small()
    wrong_batch = FingerprintFeaturizer().featurize_batch(_mols())
    with pytest.raises(ComputeError):
        model.predict_with_uncertainty(wrong_batch)


def test_metadata_declares_gradient_predictor() -> None:
    md = _small().metadata
    assert md.training_kind.value == "gradient"
    assert md.family.value == "predictor"
    assert md.featurizer_key.startswith("smiles-token")
