"""Shared fixtures for molaris-models tests."""

from __future__ import annotations

import numpy as np
import pytest

from molaris_chem import Molecule, standardize

_SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "c1ccncc1", "CCN", "CC(C)O", "c1ccsc1", "CCC(=O)O"]


@pytest.fixture(scope="session")
def molecules() -> list[Molecule]:
    return [standardize(s) for s in _SMILES]


@pytest.fixture(scope="session")
def targets() -> np.ndarray:
    return np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
