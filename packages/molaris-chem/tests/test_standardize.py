"""Tests for the N-4 standardization/validation boundary."""

from __future__ import annotations

import pytest

from molaris_chem import from_selfies, standardize, validate
from molaris_chem.molecule import Molecule
from molaris_core.errors import ChemistryError

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_SALT = "CC(=O)Oc1ccccc1C(=O)O.[Na+]"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"


def test_standardize_returns_molecule() -> None:
    mol = standardize(ASPIRIN)
    assert isinstance(mol, Molecule)
    assert mol.inchikey.startswith("BSYNRYMUTXBXSQ")


def test_standardize_desalts_largest_fragment() -> None:
    assert standardize(ASPIRIN_SALT).canonical_smiles == standardize(ASPIRIN).canonical_smiles


def test_standardize_is_canonical_and_deterministic() -> None:
    # Two different input orderings converge to one canonical form.
    a = standardize("O=C(O)c1ccccc1OC(C)=O")
    b = standardize(ASPIRIN)
    assert a.canonical_smiles == b.canonical_smiles
    assert a == b  # equality by MolId


@pytest.mark.parametrize("smiles", [ASPIRIN, CAFFEINE, "c1ccccc1", "CCO", "C1CCCCC1"])
def test_standardize_is_idempotent(smiles: str) -> None:
    """std(std(x)) == std(x) — the core standardization property."""
    once = standardize(smiles)
    twice = standardize(str(once.canonical_smiles))
    assert twice.canonical_smiles == once.canonical_smiles
    assert twice.mol_id == once.mol_id


@pytest.mark.parametrize("bad", ["", "   ", "not_a_smiles((((", "C(C(C", "[XX]"])
def test_standardize_rejects_invalid(bad: str) -> None:
    with pytest.raises(ChemistryError):
        standardize(bad)


def test_validate_valid() -> None:
    report = validate(ASPIRIN)
    assert report.is_valid
    assert report.canonical_smiles == str(standardize(ASPIRIN).canonical_smiles)
    assert report.errors == ()


def test_validate_invalid_does_not_raise() -> None:
    report = validate("not_a_smiles((((")
    assert not report.is_valid
    assert report.canonical_smiles is None
    assert report.errors


def test_validate_warns_on_multifragment() -> None:
    report = validate(ASPIRIN_SALT)
    assert report.is_valid
    assert any("fragment" in w for w in report.warnings)


def test_from_selfies_roundtrip() -> None:
    mol = standardize(CAFFEINE)
    restored = from_selfies(str(mol.to_selfies()))
    assert restored.canonical_smiles == mol.canonical_smiles


def test_from_selfies_rejects_garbage() -> None:
    with pytest.raises(ChemistryError):
        from_selfies("not-selfies")
