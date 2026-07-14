"""Tests for the featurizer seam."""

from __future__ import annotations

import numpy as np

from molaris_chem import FeatureSpec, standardize
from molaris_models.featurizers import FeatureBatch, FingerprintFeaturizer


def test_default_featurizer_dim() -> None:
    feat = FingerprintFeaturizer()
    assert feat.dim == 2048
    assert feat.spec_key == "ecfp:n2048:r2"


def test_featurize_one_molecule() -> None:
    feat = FingerprintFeaturizer(FeatureSpec(n_bits=256))
    vec = feat.featurize(standardize("CCO"))
    assert vec.shape == (256,)
    assert vec.dtype == np.float32


def test_collate_stacks() -> None:
    feat = FingerprintFeaturizer(FeatureSpec(n_bits=64))
    mols = [standardize(s) for s in ["CCO", "c1ccccc1", "CCN"]]
    batch = feat.featurize_batch(mols)
    assert isinstance(batch, FeatureBatch)
    assert batch.features.shape == (3, 64)
    assert batch.size == 3
    assert batch.dim == 64


def test_empty_collate_has_correct_width() -> None:
    feat = FingerprintFeaturizer(FeatureSpec(n_bits=32))
    batch = feat.collate([])
    assert batch.features.shape == (0, 32)
    assert batch.size == 0
