"""Tests for ingestion and its schema/quality contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from molaris_core.errors import ValidationError
from molaris_data.ingest import SourceSpec, ingest


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "data.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_ingest_reads_rows(tmp_path: Path) -> None:
    path = _write(tmp_path, "smiles,target\nCCO,1.0\nc1ccccc1,2.5\n")
    rows = ingest(SourceSpec(path=path))
    assert [r.smiles for r in rows] == ["CCO", "c1ccccc1"]
    assert [r.target for r in rows] == [1.0, 2.5]


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        ingest(SourceSpec(path=tmp_path / "nope.csv"))


def test_missing_column_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "smiles,value\nCCO,1.0\n")
    with pytest.raises(ValidationError):
        ingest(SourceSpec(path=path))


def test_non_numeric_target_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "smiles,target\nCCO,active\n")
    with pytest.raises(ValidationError):
        ingest(SourceSpec(path=path))


def test_empty_smiles_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "smiles,target\n ,1.0\n")
    with pytest.raises(ValidationError):
        ingest(SourceSpec(path=path))


def test_no_data_rows_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "smiles,target\n")
    with pytest.raises(ValidationError):
        ingest(SourceSpec(path=path))


def test_custom_column_names(tmp_path: Path) -> None:
    path = _write(tmp_path, "SMILES,pIC50\nCCO,7.1\n")
    rows = ingest(SourceSpec(path=path, smiles_column="SMILES", target_column="pIC50"))
    assert rows[0].target == 7.1
