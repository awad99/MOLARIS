"""Model-contract conformance suite — auto-runs against EVERY registered backend.

Adding a backend = register it + pass this suite. No bespoke scaffolding. The
suite verifies the intrinsic contract (metadata, featurizer, the N-2 uncertainty
guarantee, no NaN/Inf, serialization round-trip, determinism-under-seed). The
*training* behaviors (overfit-a-tiny-batch, gradient flow, checkpoint/resume,
backend-swap) live in molaris-train, where the Trainer exists.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from molaris_chem import Molecule
from molaris_core.types import Prediction
from molaris_models import (
    BatchTrainable,
    DeepEnsemblePredictor,
    Model,
    ModelRegistry,
    RandomForestQSAR,
)
from molaris_models.base import Family

INPUT_DIM = 128
BACKENDS = ModelRegistry.available()


def build_ready(
    name: str, *, molecules: list[Molecule], targets: np.ndarray, seed: int = 0
) -> Model:
    """Build a registered model and, if it trains closed-form, fit it (ready to predict)."""
    model = ModelRegistry.build(name, {"input_dim": INPUT_DIM, "seed": seed})
    if isinstance(model, BatchTrainable):
        features = model.featurizer.featurize_batch(molecules).features
        model.fit(features, targets, seed=seed)
    return model


@pytest.fixture(params=BACKENDS)
def ready_model(
    request: pytest.FixtureRequest, molecules: list[Molecule], targets: np.ndarray
) -> Model:
    return build_ready(request.param, molecules=molecules, targets=targets, seed=0)


def test_backends_are_registered() -> None:
    assert "fingerprint-mlp" in BACKENDS
    assert "random-forest-qsar" in BACKENDS


def test_metadata_is_consistent(ready_model: Model) -> None:
    md = ready_model.metadata
    assert md.name
    assert md.family in (Family.PREDICTOR, Family.GENERATOR)
    assert md.featurizer_key == ready_model.featurizer.spec_key


def test_featurizer_produces_batch(ready_model: Model, molecules: list[Molecule]) -> None:
    # Backend-agnostic: the representation dimensionality is featurizer-specific
    # (fingerprint width vs token sequence length), so only assert it is present.
    batch = ready_model.featurizer.featurize_batch(molecules)
    assert ready_model.featurizer.dim > 0
    assert batch.size == len(molecules)


def test_predict_returns_uncertainty_per_input(
    ready_model: Model, molecules: list[Molecule]
) -> None:
    preds = ready_model.predict_molecules(molecules)
    assert len(preds) == len(molecules)
    assert all(isinstance(p, Prediction) for p in preds)


def test_uncertainty_contract_n2(ready_model: Model, molecules: list[Molecule]) -> None:
    """Every prediction has a finite, non-negative uncertainty (N-2)."""
    for p in ready_model.predict_molecules(molecules):
        assert math.isfinite(p.value)
        assert math.isfinite(p.uncertainty)
        assert p.uncertainty >= 0.0
        assert p.calibration_ref  # explicit calibration reference, never blank


def test_no_nan_or_inf(ready_model: Model, molecules: list[Molecule]) -> None:
    values = [p.value for p in ready_model.predict_molecules(molecules)]
    assert np.all(np.isfinite(values))


def test_num_parameters_non_negative(ready_model: Model) -> None:
    assert ready_model.num_parameters() >= 0


def test_empty_batch_returns_empty(ready_model: Model) -> None:
    empty = ready_model.featurizer.featurize_batch([])
    assert ready_model.predict_with_uncertainty(empty) == []


def test_serialization_round_trip(
    ready_model: Model, molecules: list[Molecule], tmp_path: Path
) -> None:
    before = ready_model.predict_molecules(molecules)
    ready_model.save(tmp_path)
    loaded = type(ready_model).load(tmp_path)
    after = loaded.predict_molecules(molecules)
    for a, b in zip(before, after, strict=True):
        assert a.value == pytest.approx(b.value, abs=1e-5)
        assert a.uncertainty == pytest.approx(b.uncertainty, abs=1e-5)


def test_determinism_under_seed(molecules: list[Molecule], targets: np.ndarray) -> None:
    for name in BACKENDS:
        a = build_ready(name, molecules=molecules, targets=targets, seed=7)
        b = build_ready(name, molecules=molecules, targets=targets, seed=7)
        pa = a.predict_molecules(molecules)
        pb = b.predict_molecules(molecules)
        for x, y in zip(pa, pb, strict=True):
            assert x.value == pytest.approx(y.value, abs=1e-6)


def test_backend_types_present() -> None:
    # Explicit: one torch backend, one non-torch backend.
    assert issubclass(DeepEnsemblePredictor, Model)
    assert issubclass(RandomForestQSAR, Model)
