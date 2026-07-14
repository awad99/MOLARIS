"""Tests for featurization: shapes, determinism, and spec validation."""

from __future__ import annotations

import numpy as np
import pytest

from molaris_chem import FeatureSpec, featurize, standardize
from molaris_core.errors import ChemistryError

MOL = standardize("CC(=O)Oc1ccccc1C(=O)O")


def test_ecfp_shape_and_dtype() -> None:
    vec = featurize(MOL, FeatureSpec(kind="ecfp", n_bits=1024))
    assert vec.shape == (1024,)
    assert vec.dtype == np.float32
    assert set(np.unique(vec)).issubset({0.0, 1.0})
    assert vec.sum() > 0


def test_maccs_shape() -> None:
    assert featurize(MOL, FeatureSpec(kind="maccs")).shape == (167,)


def test_descriptor_shape_matches_spec_dim() -> None:
    spec = FeatureSpec(kind="descriptors")
    assert featurize(MOL, spec).shape == (spec.dim,)


def test_default_spec_is_ecfp_2048() -> None:
    spec = FeatureSpec()
    assert spec.kind == "ecfp"
    assert spec.dim == 2048
    assert featurize(MOL).shape == (2048,)


def test_featurization_is_deterministic() -> None:
    a = featurize(MOL, FeatureSpec(n_bits=512))
    b = featurize(MOL, FeatureSpec(n_bits=512))
    assert np.array_equal(a, b)


def test_spec_key_is_stable() -> None:
    assert FeatureSpec(kind="ecfp", n_bits=2048, radius=2).key() == "ecfp:n2048:r2"


@pytest.mark.parametrize(
    "kwargs",
    [{"kind": "bogus"}, {"n_bits": 0}, {"n_bits": -1}, {"radius": -1}],
)
def test_spec_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ChemistryError):
        FeatureSpec(**kwargs)  # type: ignore[arg-type]
