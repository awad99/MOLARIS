"""Tests for curation: standardization, dedup, and target aggregation."""

from __future__ import annotations

from molaris_data.curate import curate
from molaris_data.ingest import RawRow


def test_curate_valid_rows() -> None:
    rows = [RawRow("CCO", 1.0), RawRow("c1ccccc1", 2.0)]
    dataset, report = curate(rows, name="d")
    assert report.n_valid == 2
    assert report.n_invalid == 0
    assert len(dataset) == 2


def test_curate_drops_invalid() -> None:
    rows = [RawRow("CCO", 1.0), RawRow("not_a_smiles((((", 9.0)]
    dataset, report = curate(rows)
    assert report.n_invalid == 1
    assert "not_a_smiles((((" in report.invalid_smiles
    assert len(dataset) == 1


def test_curate_dedupes_by_identity_and_averages_regression() -> None:
    # Same molecule expressed two ways; regression targets are averaged.
    rows = [RawRow("c1ccccc1", 2.0), RawRow("C1=CC=CC=C1", 4.0)]
    dataset, report = curate(rows, task="regression")
    assert report.n_duplicates == 1
    assert len(dataset) == 1
    assert dataset.targets[0] == 3.0


def test_curate_classification_majority_vote() -> None:
    rows = [RawRow("CCO", 1.0), RawRow("CCO", 1.0), RawRow("CCO", 0.0)]
    dataset, _report = curate(rows, task="classification")
    assert len(dataset) == 1
    assert dataset.targets[0] == 1.0  # 2 of 3 positive


def test_curate_preserves_first_seen_order() -> None:
    rows = [RawRow("c1ccncc1", 1.0), RawRow("CCO", 2.0), RawRow("c1ccccc1", 3.0)]
    dataset, _ = curate(rows)
    smiles = [str(m.canonical_smiles) for m in dataset.molecules]
    assert smiles[0].count("n") == 1  # pyridine first
