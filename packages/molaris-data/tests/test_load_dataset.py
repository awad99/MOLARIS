"""Tests for the end-to-end load_dataset convenience over the sealed fixture."""

from __future__ import annotations

from pathlib import Path

from molaris_data import SourceSpec, detect_leakage, load_dataset

FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "pdac_activity.csv"


def test_fixture_loads_curates_and_splits_cleanly() -> None:
    spec = SourceSpec(path=FIXTURE, task="regression", name="pdac")
    split, report = load_dataset(spec, test_fraction=0.25, seed=7)
    assert report.n_invalid == 0
    assert report.n_valid == len(split.train) + len(split.test)
    assert detect_leakage(split).clean


def test_fixture_split_hash_is_stable() -> None:
    spec = SourceSpec(path=FIXTURE, task="regression", name="pdac")
    a, _ = load_dataset(spec, test_fraction=0.25, seed=7)
    b, _ = load_dataset(spec, test_fraction=0.25, seed=7)
    assert a.content_hash == b.content_hash
