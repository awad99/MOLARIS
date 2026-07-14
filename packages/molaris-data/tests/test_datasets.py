"""Tests for the MoleculeNet catalog and CSV conversion (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from molaris_core.errors import ValidationError
from molaris_data import available_datasets, dataset_spec, load_dataset
from molaris_data.datasets import build_smiles_target_csv
from molaris_data.ingest import SourceSpec

_RAW = (
    "CMPD_CHEMBLID,exp,smiles\n"
    "C1,3.54,CCO\n"
    "C2,2.10,c1ccccc1\n"
    "C3,,CCN\n"  # missing target -> skipped
    "C4,notnum,CCC\n"  # non-numeric target -> skipped
    "C5,1.00,\n"  # missing smiles -> skipped
    "C6,4.20,CC(=O)O\n"
)


def test_catalog_lists_practical_datasets() -> None:
    names = available_datasets()
    assert "lipophilicity" in names
    assert "esol" in names
    assert dataset_spec("lipophilicity").n_rows > 1000


def test_dataset_spec_unknown_raises() -> None:
    with pytest.raises(ValidationError):
        dataset_spec("not-a-dataset")


def test_build_csv_filters_bad_rows(tmp_path: Path) -> None:
    spec = dataset_spec("lipophilicity")  # columns smiles/exp match _RAW
    dest = tmp_path / "lipophilicity.csv"
    written, n = build_smiles_target_csv(_RAW, spec, dest)
    assert written == dest
    assert n == 3  # only the 3 fully-valid rows
    text = dest.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "smiles,target"


def test_converted_csv_loads_and_splits(tmp_path: Path) -> None:
    spec = dataset_spec("lipophilicity")
    dest = tmp_path / "d.csv"
    build_smiles_target_csv(_RAW, spec, dest)
    split, report = load_dataset(
        SourceSpec(path=dest, task="regression", name="lipo"), test_fraction=0.34, seed=0
    )
    assert report.n_valid == 3
    assert len(split.train) + len(split.test) == 3


def test_build_csv_missing_column_raises(tmp_path: Path) -> None:
    spec = dataset_spec("esol")  # expects a different target column name
    with pytest.raises(ValidationError):
        build_smiles_target_csv("a,b\n1,2\n", spec, tmp_path / "x.csv")


def test_build_csv_no_usable_rows_raises(tmp_path: Path) -> None:
    spec = dataset_spec("lipophilicity")
    with pytest.raises(ValidationError):
        build_smiles_target_csv("smiles,exp\n,\n", spec, tmp_path / "x.csv")
