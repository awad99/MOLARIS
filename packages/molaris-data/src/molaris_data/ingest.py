"""Ingestion from tabular sources (CSV) with a schema/quality contract.

``ingest`` is deliberately dumb: it reads rows and enforces the *schema*
(required columns present, target parseable as a number). Chemical validity is
*not* checked here — that is ``curate``'s job, so ingestion stays a thin,
representation-free boundary.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from molaris_core.errors import ValidationError
from molaris_data.dataset import Task

__all__ = ["RawRow", "SourceSpec", "ingest"]


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Where and how to read a tabular molecular dataset.

    Attributes:
        path: CSV file path.
        smiles_column: column holding SMILES strings.
        target_column: column holding the scalar label.
        task: regression or classification (affects downstream validation).
        name: logical dataset name (flows into the dataset identity).
    """

    path: Path
    smiles_column: str = "smiles"
    target_column: str = "target"
    task: Task = "regression"
    name: str = "dataset"

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))


@dataclass(frozen=True, slots=True)
class RawRow:
    """A single ingested row prior to standardization."""

    smiles: str
    target: float


def ingest(spec: SourceSpec) -> list[RawRow]:
    """Read ``spec.path`` into raw rows, enforcing the column/type schema.

    Raises:
        ValidationError: if the file is missing, columns are absent, or a target
            value is non-numeric.
    """
    if not spec.path.exists():
        raise ValidationError("Source file not found", context={"path": str(spec.path)})

    rows: list[RawRow] = []
    with spec.path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        for column in (spec.smiles_column, spec.target_column):
            if column not in header:
                raise ValidationError(
                    "Required column missing",
                    context={"column": column, "columns": list(header)},
                )
        for line_no, raw in enumerate(reader, start=2):
            smiles = (raw.get(spec.smiles_column) or "").strip()
            target_str = (raw.get(spec.target_column) or "").strip()
            if not smiles:
                raise ValidationError("Empty SMILES cell", context={"line": line_no})
            try:
                target = float(target_str)
            except ValueError as exc:
                raise ValidationError(
                    "Non-numeric target",
                    context={"line": line_no, "value": target_str},
                ) from exc
            rows.append(RawRow(smiles=smiles, target=target))

    if not rows:
        raise ValidationError("Source contained no data rows", context={"path": str(spec.path)})
    return rows
