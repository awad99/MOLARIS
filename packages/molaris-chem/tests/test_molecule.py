"""Tests for the immutable Molecule value object."""

from __future__ import annotations

import pytest

from molaris_chem import standardize
from molaris_chem.molecule import Molecule
from molaris_core.errors import ChemistryError
from molaris_core.types import SMILES, MolId


def test_identity_and_hash_by_mol_id() -> None:
    a = standardize("c1ccccc1")
    b = standardize("C1=CC=CC=C1")  # same molecule, different input
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1


def test_inequality_with_other_type() -> None:
    assert standardize("CCO") != "CCO"


def test_num_atoms_and_rdkit_mol() -> None:
    mol = standardize("CCO")
    assert mol.num_atoms == 3
    assert mol.rdkit_mol.GetNumAtoms() == 3


def test_to_dict_is_json_safe() -> None:
    mol = standardize("CCO")
    d = mol.to_dict()
    assert d == {"canonical_smiles": str(mol.canonical_smiles), "inchikey": mol.inchikey}


def test_repr_mentions_smiles_and_inchikey() -> None:
    mol = standardize("CCO")
    text = repr(mol)
    assert str(mol.canonical_smiles) in text
    assert mol.inchikey in text


def test_scaffold_of_ring_system() -> None:
    assert standardize("CC(=O)Oc1ccccc1C(=O)O").murcko_scaffold() == "c1ccccc1"


def test_post_init_coerces_str_smiles() -> None:
    mol = Molecule(canonical_smiles="CCO", mol_id=MolId("KEY"))  # type: ignore[arg-type]
    assert isinstance(mol.canonical_smiles, SMILES)


def test_post_init_rejects_non_molid() -> None:
    with pytest.raises(ChemistryError):
        Molecule(canonical_smiles=SMILES("CCO"), mol_id="not-a-molid")  # type: ignore[arg-type]
