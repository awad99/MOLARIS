"""molaris-data — reproducible ingest, curation, and scaffold-aware splits.

Raw tabular sources are ingested (schema-checked), curated through the N-4
chemistry boundary (standardize + dedupe), and split by scaffold deterministically
with a standing leakage guard (R1). Datasets are content-addressed so "the same
data" hashes identically across runs (N-3).
"""

from __future__ import annotations

from molaris_data.curate import CurationReport, curate
from molaris_data.dataset import Dataset, DatasetSplit, LabeledMolecule, Task
from molaris_data.datasets import (
    CATALOG,
    MoleculeNetSpec,
    available_datasets,
    dataset_spec,
    fetch_moleculenet,
)
from molaris_data.ingest import RawRow, SourceSpec, ingest
from molaris_data.split import LeakageReport, detect_leakage, scaffold_split

__version__ = "0.1.0"


def load_dataset(
    spec: SourceSpec,
    *,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[DatasetSplit, CurationReport]:
    """Ingest → curate → scaffold-split in one call (the common path)."""
    rows = ingest(spec)
    dataset, report = curate(rows, task=spec.task, name=spec.name)
    split = scaffold_split(dataset, test_fraction=test_fraction, seed=seed)
    return split, report


__all__ = [
    "CATALOG",
    "CurationReport",
    "Dataset",
    "DatasetSplit",
    "LabeledMolecule",
    "LeakageReport",
    "MoleculeNetSpec",
    "RawRow",
    "SourceSpec",
    "Task",
    "__version__",
    "available_datasets",
    "curate",
    "dataset_spec",
    "detect_leakage",
    "fetch_moleculenet",
    "ingest",
    "load_dataset",
    "scaffold_split",
]
