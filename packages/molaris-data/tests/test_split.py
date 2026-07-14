"""Tests for scaffold-aware splitting and the leakage guard."""

from __future__ import annotations

import pytest

from molaris_core.errors import ValidationError
from molaris_data.dataset import Dataset, DatasetSplit
from molaris_data.split import detect_leakage, scaffold_split


def test_split_is_deterministic(small_dataset: Dataset) -> None:
    a = scaffold_split(small_dataset, test_fraction=0.3, seed=1)
    b = scaffold_split(small_dataset, test_fraction=0.3, seed=1)
    assert a.content_hash == b.content_hash
    assert a.train.content_hash == b.train.content_hash


def test_split_seed_changes_partition(small_dataset: Dataset) -> None:
    a = scaffold_split(small_dataset, test_fraction=0.3, seed=1)
    b = scaffold_split(small_dataset, test_fraction=0.3, seed=999)
    assert a.content_hash != b.content_hash


def test_split_partitions_are_nonempty_and_cover(small_dataset: Dataset) -> None:
    split = scaffold_split(small_dataset, test_fraction=0.3, seed=3)
    assert len(split.train) > 0
    assert len(split.test) > 0
    assert len(split.train) + len(split.test) == len(small_dataset)


def test_no_scaffold_or_identity_crosses(small_dataset: Dataset) -> None:
    split = scaffold_split(small_dataset, test_fraction=0.3, seed=5)
    report = detect_leakage(split)
    assert report.clean
    assert report.shared_ids == ()
    assert report.shared_scaffolds == ()


def test_empty_dataset_raises() -> None:
    with pytest.raises(ValidationError):
        scaffold_split(Dataset("d", "regression", ()), test_fraction=0.2)


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
def test_bad_fraction_raises(small_dataset: Dataset, frac: float) -> None:
    with pytest.raises(ValidationError):
        scaffold_split(small_dataset, test_fraction=frac)


def test_detect_leakage_flags_overlap(small_dataset: Dataset) -> None:
    # Force a leak: same dataset on both sides.
    leaky = DatasetSplit(train=small_dataset, test=small_dataset, seed=0)
    report = detect_leakage(leaky)
    assert not report.clean
    assert report.shared_ids


def test_detect_leakage_raise_on_leak(small_dataset: Dataset) -> None:
    leaky = DatasetSplit(train=small_dataset, test=small_dataset, seed=0)
    with pytest.raises(ValidationError):
        detect_leakage(leaky, raise_on_leak=True)
