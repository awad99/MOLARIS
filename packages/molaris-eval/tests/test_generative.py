"""Tests for set-level generative metrics."""

from __future__ import annotations

import pytest

from molaris_chem import standardize
from molaris_eval import (
    generative_report,
    internal_diversity,
    kl_divergence_descriptors,
    novelty,
    scaffold_diversity,
    uniqueness,
    validity,
)


def _mols(smiles: list[str]) -> list:
    return [standardize(s) for s in smiles]


def test_validity_fraction() -> None:
    assert validity(["CCO", "c1ccccc1", "not_valid(("]) == pytest.approx(2 / 3)
    assert validity([]) == 0.0


def test_uniqueness() -> None:
    mols = _mols(["CCO", "C1=CC=CC=C1", "c1ccccc1"])  # benzene twice
    assert uniqueness(mols) == pytest.approx(2 / 3)
    assert uniqueness([]) == 0.0


def test_novelty_against_reference() -> None:
    gen = _mols(["CCO", "c1ccccc1"])
    ref = _mols(["CCO"])
    assert novelty(gen, ref) == pytest.approx(0.5)


def test_scaffold_diversity() -> None:
    mols = _mols(["c1ccccc1", "Cc1ccccc1", "c1ccncc1"])  # 2 distinct scaffolds
    assert scaffold_diversity(mols) == pytest.approx(2 / 3)


def test_internal_diversity_range() -> None:
    mols = _mols(["CCO", "c1ccc2ccccc2c1", "CC(=O)Oc1ccccc1C(=O)O"])
    div = internal_diversity(mols)
    assert 0.0 <= div <= 1.0
    assert internal_diversity(mols[:1]) == 0.0  # <2 molecules


def test_kl_divergence_zero_for_same_distribution() -> None:
    mols = _mols(["CCO", "c1ccccc1", "CCN", "CCC(=O)O"])
    assert kl_divergence_descriptors(mols, mols) == pytest.approx(0.0, abs=1e-9)


def test_kl_divergence_empty_is_inf() -> None:
    assert kl_divergence_descriptors([], _mols(["CCO"])) == float("inf")


def test_generative_report_panel() -> None:
    report = generative_report(["CCO", "c1ccccc1", "CCN", "bad(("], reference=_mols(["CCO"]))
    assert report.validity == pytest.approx(3 / 4)
    d = report.as_dict()
    assert set(d) == {
        "validity",
        "uniqueness",
        "novelty",
        "internal_diversity",
        "scaffold_diversity",
    }
