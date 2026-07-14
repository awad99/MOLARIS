"""Curation: standardize raw rows into a validated, deduplicated dataset.

Every SMILES passes through the N-4 boundary (``molaris_chem.standardize``);
unparseable rows are dropped and recorded rather than aborting the batch.
Duplicates (same InChIKey) are collapsed deterministically: their targets are
aggregated (mean for regression, majority for classification) so the curated
dataset has exactly one record per molecular identity.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from molaris_chem import Molecule, standardize
from molaris_core.errors import ChemistryError
from molaris_data.dataset import Dataset, LabeledMolecule, Task
from molaris_data.ingest import RawRow

__all__ = ["CurationReport", "curate"]


@dataclass(frozen=True, slots=True)
class CurationReport:
    """What curation did to a batch.

    Attributes:
        n_input: rows received.
        n_valid: distinct valid molecules retained.
        n_invalid: rows dropped for failing standardization.
        n_duplicates: valid rows collapsed into an existing identity.
        invalid_smiles: the dropped inputs (for triage).
    """

    n_input: int
    n_valid: int
    n_invalid: int
    n_duplicates: int
    invalid_smiles: tuple[str, ...] = field(default_factory=tuple)


def _aggregate(task: Task, targets: list[float]) -> float:
    if task == "classification":
        # Majority vote; ties resolve to 1 (positive class) deterministically.
        positives = sum(1 for t in targets if t >= 0.5)
        return 1.0 if positives * 2 >= len(targets) else 0.0
    return sum(targets) / len(targets)


def curate(
    rows: list[RawRow],
    *,
    task: Task = "regression",
    name: str = "dataset",
) -> tuple[Dataset, CurationReport]:
    """Standardize + dedupe raw rows into a :class:`Dataset` (+ report)."""
    invalid: list[str] = []
    # Preserve first-seen order of identities for a deterministic record order.
    order: list[str] = []
    by_key: dict[str, list[float]] = defaultdict(list)
    mol_by_key: dict[str, Molecule] = {}
    duplicates = 0

    for row in rows:
        try:
            mol = standardize(row.smiles)
        except ChemistryError:
            invalid.append(row.smiles)
            continue
        key = mol.inchikey
        if key not in mol_by_key:
            mol_by_key[key] = mol
            order.append(key)
        else:
            duplicates += 1
        by_key[key].append(row.target)

    records = tuple(
        LabeledMolecule(molecule=mol_by_key[key], target=_aggregate(task, by_key[key]))
        for key in order
    )
    dataset = Dataset(name=name, task=task, records=records)
    report = CurationReport(
        n_input=len(rows),
        n_valid=len(records),
        n_invalid=len(invalid),
        n_duplicates=duplicates,
        invalid_smiles=tuple(invalid),
    )
    return dataset, report
