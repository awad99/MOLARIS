"""Backend-specific tests beyond the shared conformance suite."""

from __future__ import annotations

import numpy as np
import pytest

from molaris_chem import standardize
from molaris_core.errors import ComputeError
from molaris_models import DeepEnsemblePredictor, RandomForestQSAR, Task


def _mols() -> list:
    return [standardize(s) for s in ["CCO", "c1ccccc1", "CCN", "CC(=O)O"]]


def test_ensemble_uncertainty_is_positive_with_members() -> None:
    model = DeepEnsemblePredictor(input_dim=128, n_members=4, seed=1)
    preds = model.predict_molecules(_mols())
    # Independently-initialized members disagree → non-zero spread.
    assert any(p.uncertainty > 0 for p in preds)


def test_single_member_zero_uncertainty_is_valid() -> None:
    model = DeepEnsemblePredictor(input_dim=128, n_members=1, mc_dropout_samples=1, seed=1)
    preds = model.predict_molecules(_mols())
    assert all(p.uncertainty == 0.0 for p in preds)


def test_mc_dropout_adds_uncertainty() -> None:
    model = DeepEnsemblePredictor(
        input_dim=128, n_members=1, mc_dropout_samples=16, dropout=0.3, seed=1
    )
    preds = model.predict_molecules(_mols())
    assert any(p.uncertainty > 0 for p in preds)


def test_ensemble_rejects_bad_task() -> None:
    with pytest.raises(ComputeError):
        DeepEnsemblePredictor(input_dim=16, task=Task.GENERATION)


def test_classification_values_are_probabilities() -> None:
    model = DeepEnsemblePredictor(input_dim=64, task=Task.CLASSIFICATION, n_members=3)
    for p in model.predict_molecules(_mols()):
        assert 0.0 <= p.value <= 1.0


def test_random_forest_requires_fit() -> None:
    model = RandomForestQSAR(input_dim=64, n_estimators=10)
    with pytest.raises(ComputeError):
        model.predict_molecules(_mols())


def test_random_forest_classification() -> None:
    mols = _mols()
    model = RandomForestQSAR(input_dim=64, task=Task.CLASSIFICATION, n_estimators=15)
    x = model.featurizer.featurize_batch(mols).features
    model.fit(x, np.array([0, 1, 0, 1]), seed=0)
    preds = model.predict_molecules(mols)
    assert all(0.0 <= p.value <= 1.0 for p in preds)
    assert model.num_parameters() > 0
