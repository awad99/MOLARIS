"""Tests for structural-alert and property filters."""

from __future__ import annotations

from molaris_chem import brenk_filter, pains_filter, property_filter, standardize
from molaris_chem.filters import FilterResult, PropertyRange, passes_all

ASPIRIN = standardize("CC(=O)Oc1ccccc1C(=O)O")
# A catechol — a classic PAINS/Brenk-flagged motif.
CATECHOL = standardize("Oc1ccccc1O")


def test_clean_molecule_passes_pains() -> None:
    result = pains_filter(ASPIRIN)
    assert isinstance(result, FilterResult)
    assert result.passed
    assert result.reasons == ()


def test_catechol_flagged_by_brenk() -> None:
    result = brenk_filter(CATECHOL)
    assert not result.passed
    assert result.reasons  # names the alert(s)


def test_property_filter_default_pass() -> None:
    assert property_filter(ASPIRIN).passed


def test_property_filter_reports_violations() -> None:
    tight = PropertyRange(min_mw=1000.0, max_mw=2000.0)
    result = property_filter(ASPIRIN, tight)
    assert not result.passed
    assert any("mw=" in r for r in result.reasons)


def test_property_filter_logp_and_hbond_bounds() -> None:
    result = property_filter(
        ASPIRIN, PropertyRange(max_logp=-5.0, max_h_donors=0, max_h_acceptors=0)
    )
    assert not result.passed
    assert any("logp=" in r for r in result.reasons)
    assert any("hba=" in r for r in result.reasons)


def test_passes_all_composes_filters() -> None:
    # Aspirin is clean for PAINS + property ranges (its ester does trip Brenk).
    assert passes_all(ASPIRIN, filters=("PAINS", "property")) is True
    assert passes_all(CATECHOL, filters=("BRENK",)) is False
