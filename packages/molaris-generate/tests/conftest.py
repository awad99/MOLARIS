"""Shared fixtures for molaris-generate tests."""

from __future__ import annotations

import pytest

from molaris_chem import Molecule, standardize
from molaris_models import DeepEnsemblePredictor

_SEED_SMILES = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "c1ccncc1", "CCN", "CC(C)O"]


@pytest.fixture
def seeds() -> list[Molecule]:
    return [standardize(s) for s in _SEED_SMILES]


@pytest.fixture
def predictor() -> DeepEnsemblePredictor:
    # Untrained but deterministic (seeded); predictions are stable across calls.
    return DeepEnsemblePredictor(input_dim=256, n_members=2, seed=0)
