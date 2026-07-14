"""Shared fixtures for molaris-data tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from molaris_chem import standardize
from molaris_data.dataset import Dataset, LabeledMolecule

# A handful of scaffold-distinct molecules for split/leakage tests.
_SMILES = [
    "c1ccccc1",  # benzene
    "Cc1ccccc1",  # toluene (same benzene scaffold)
    "c1ccncc1",  # pyridine
    "c1ccc2ccccc2c1",  # naphthalene
    "C1CCCCC1",  # cyclohexane
    "c1ccc2[nH]ccc2c1",  # indole
    "C1CCNCC1",  # piperidine
    "c1ccc(-c2ccccc2)cc1",  # biphenyl
]

FIXTURE_CSV = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "pdac_activity.csv"


@pytest.fixture
def small_dataset() -> Dataset:
    records = tuple(
        LabeledMolecule(molecule=standardize(smi), target=float(i)) for i, smi in enumerate(_SMILES)
    )
    return Dataset(name="toy", task="regression", records=records)
