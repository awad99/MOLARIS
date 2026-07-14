"""Tests for dataset value objects and content addressing."""

from __future__ import annotations

import pytest

from molaris_chem import standardize
from molaris_core.errors import ValidationError
from molaris_data.dataset import Dataset, LabeledMolecule


def _rec(smi: str, target: float) -> LabeledMolecule:
    return LabeledMolecule(molecule=standardize(smi), target=target)


def test_labeled_molecule_rejects_non_numeric_target() -> None:
    with pytest.raises(ValidationError):
        LabeledMolecule(molecule=standardize("CCO"), target="high")  # type: ignore[arg-type]


def test_content_hash_is_order_invariant() -> None:
    a = Dataset("d", "regression", (_rec("CCO", 1.0), _rec("c1ccccc1", 2.0)))
    b = Dataset("d", "regression", (_rec("c1ccccc1", 2.0), _rec("CCO", 1.0)))
    assert a.content_hash == b.content_hash


def test_content_hash_changes_with_target() -> None:
    a = Dataset("d", "regression", (_rec("CCO", 1.0),))
    b = Dataset("d", "regression", (_rec("CCO", 2.0),))
    assert a.content_hash != b.content_hash


def test_classification_targets_must_be_binary() -> None:
    with pytest.raises(ValidationError):
        Dataset("d", "classification", (_rec("CCO", 0.5),))


def test_rejects_unknown_task() -> None:
    with pytest.raises(ValidationError):
        Dataset("d", "ranking", (_rec("CCO", 1.0),))  # type: ignore[arg-type]


def test_rejects_empty_name() -> None:
    with pytest.raises(ValidationError):
        Dataset("  ", "regression", (_rec("CCO", 1.0),))


def test_iter_len_getitem_and_accessors() -> None:
    ds = Dataset("d", "regression", (_rec("CCO", 1.0), _rec("c1ccccc1", 2.0)))
    assert len(ds) == 2
    assert ds[0].target == 1.0
    assert list(ds)[1].target == 2.0
    assert ds.targets == (1.0, 2.0)
    assert len(ds.molecules) == 2


def test_subset_selects_indices() -> None:
    ds = Dataset("d", "regression", (_rec("CCO", 1.0), _rec("c1ccccc1", 2.0), _rec("CCN", 3.0)))
    sub = ds.subset([0, 2], name="sub")
    assert sub.name == "sub"
    assert sub.targets == (1.0, 3.0)
