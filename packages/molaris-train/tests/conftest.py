"""Shared fixtures for molaris-train tests."""

from __future__ import annotations

import pytest

from molaris_chem import standardize
from molaris_data.dataset import Dataset, LabeledMolecule

# A tiny regression dataset with a learnable signal (target ~ heavy-atom count).
_ROWS = [
    ("CCO", 3.0),
    ("CCN", 3.0),
    ("c1ccccc1", 6.0),
    ("c1ccncc1", 6.0),
    ("CC(=O)O", 4.0),
    ("CCC(=O)O", 5.0),
    ("c1ccc2ccccc2c1", 10.0),
    ("C1CCCCC1", 6.0),
    ("CCOCC", 5.0),
    ("CC(C)O", 4.0),
    ("c1ccsc1", 5.0),
    ("CCCCO", 5.0),
]


@pytest.fixture(scope="session")
def reg_dataset() -> Dataset:
    records = tuple(LabeledMolecule(molecule=standardize(s), target=t) for s, t in _ROWS)
    return Dataset(name="toy-reg", task="regression", records=records)
