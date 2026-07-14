"""Tests for descriptors, QED, SA score, and Lipinski."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from molaris_chem import descriptors, lipinski, qed, sa_score, standardize
from molaris_chem.descriptors import _sa_proxy

if TYPE_CHECKING:
    from rdkit.Chem import Mol

ASPIRIN = standardize("CC(=O)Oc1ccccc1C(=O)O")
IBUPROFEN = standardize("CC(C)Cc1ccc(C(C)C(=O)O)cc1")


def test_qed_in_unit_interval() -> None:
    assert 0.0 <= qed(ASPIRIN) <= 1.0


def test_sa_score_on_scale() -> None:
    assert 1.0 <= sa_score(ASPIRIN) <= 10.0


def test_sa_score_uses_injected_scorer() -> None:
    def fake(_mol: Mol) -> float:
        return 3.14

    assert sa_score(ASPIRIN, scorer=fake) == pytest.approx(3.14)


def test_sa_proxy_is_clamped() -> None:
    val = _sa_proxy(ASPIRIN.rdkit_mol)
    assert 1.0 <= val <= 10.0


def test_lipinski_report_fields() -> None:
    report = lipinski(IBUPROFEN)
    assert report.molecular_weight > 0
    assert report.violations >= 0
    assert report.passes is True


def test_lipinski_violations_for_large_molecule() -> None:
    # A big, greasy peptide-ish structure should violate at least one rule.
    big = standardize("C" * 40)
    assert lipinski(big).violations >= 1


def test_descriptor_panel_keys_stable() -> None:
    panel = descriptors(ASPIRIN)
    assert set(panel) == {
        "molecular_weight",
        "logp",
        "tpsa",
        "num_h_donors",
        "num_h_acceptors",
        "num_rotatable_bonds",
        "num_aromatic_rings",
        "num_rings",
        "fraction_csp3",
        "num_heavy_atoms",
    }
    assert panel["num_aromatic_rings"] == 1.0
