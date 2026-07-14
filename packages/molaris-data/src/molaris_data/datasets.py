"""Real, standard molecular datasets (MoleculeNet) — the practical data source.

The tiny bundled fixture is only for smoke tests. For real training, fetch a
standard benchmark: these are widely-used, appropriately-sized labeled activity
sets. ``fetch_moleculenet`` downloads one and rewrites it into the platform's
``smiles,target`` schema; the parsing/conversion is separated from the network
call so it is fully unit-tested (the download itself is exercised on Colab).
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from molaris_core.errors import ValidationError
from molaris_data.dataset import Task

__all__ = [
    "CATALOG",
    "MoleculeNetSpec",
    "available_datasets",
    "build_smiles_target_csv",
    "dataset_spec",
    "fetch_moleculenet",
]

_BASE = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets"


@dataclass(frozen=True, slots=True)
class MoleculeNetSpec:
    """Where a MoleculeNet dataset lives and how to read it."""

    name: str
    url: str
    smiles_column: str
    target_column: str
    task: Task
    n_rows: int
    description: str


#: Verified MoleculeNet datasets (URL + columns confirmed against the source).
CATALOG: dict[str, MoleculeNetSpec] = {
    "lipophilicity": MoleculeNetSpec(
        "lipophilicity",
        f"{_BASE}/Lipophilicity.csv",
        "smiles",
        "exp",
        "regression",
        4200,
        "Octanol/water distribution coefficient (logD) — ~4.2k compounds.",
    ),
    "esol": MoleculeNetSpec(
        "esol",
        f"{_BASE}/delaney-processed.csv",
        "smiles",
        "measured log solubility in mols per litre",
        "regression",
        1128,
        "Aqueous solubility (ESOL/Delaney) — ~1.1k compounds.",
    ),
    "freesolv": MoleculeNetSpec(
        "freesolv",
        f"{_BASE}/SAMPL.csv",
        "smiles",
        "expt",
        "regression",
        642,
        "Hydration free energy (FreeSolv) — ~0.6k compounds.",
    ),
    "bace": MoleculeNetSpec(
        "bace",
        f"{_BASE}/bace.csv",
        "mol",
        "pIC50",
        "regression",
        1513,
        "BACE-1 inhibition pIC50 — ~1.5k compounds.",
    ),
    "bbbp": MoleculeNetSpec(
        "bbbp",
        f"{_BASE}/BBBP.csv",
        "smiles",
        "p_np",
        "classification",
        2050,
        "Blood-brain-barrier penetration (0/1) — ~2k compounds.",
    ),
}


def available_datasets() -> list[str]:
    """Names of the datasets that can be fetched."""
    return sorted(CATALOG)


def dataset_spec(name: str) -> MoleculeNetSpec:
    """Look up a dataset spec (raises for an unknown name)."""
    key = name.lower()
    if key not in CATALOG:
        raise ValidationError(
            "Unknown dataset", context={"name": name, "available": available_datasets()}
        )
    return CATALOG[key]


def _rows_to_pairs(
    rows: Iterable[dict[str, str]], smiles_column: str, target_column: str
) -> list[tuple[str, float]]:
    """Extract (smiles, target) pairs, skipping empty/non-numeric rows."""
    pairs: list[tuple[str, float]] = []
    for row in rows:
        smiles = (row.get(smiles_column) or "").strip()
        raw_target = (row.get(target_column) or "").strip()
        if not smiles or not raw_target:
            continue
        try:
            target = float(raw_target)
        except ValueError:
            continue
        pairs.append((smiles, target))
    return pairs


def build_smiles_target_csv(
    raw_csv_text: str, spec: MoleculeNetSpec, dest: Path
) -> tuple[Path, int]:
    """Convert a raw MoleculeNet CSV into the ``smiles,target`` schema.

    Returns the destination path and the number of rows written. Raises if the
    expected columns are missing or nothing usable was found.
    """
    reader = csv.DictReader(io.StringIO(raw_csv_text))
    header = reader.fieldnames or []
    for column in (spec.smiles_column, spec.target_column):
        if column not in header:
            raise ValidationError(
                "Expected column missing from source",
                context={"column": column, "columns": list(header)},
            )
    pairs = _rows_to_pairs(reader, spec.smiles_column, spec.target_column)
    if not pairs:
        raise ValidationError("No usable rows in source", context={"dataset": spec.name})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "target"])
        writer.writerows(pairs)
    return dest, len(pairs)


def _download_text(url: str) -> str:  # pragma: no cover - network I/O (run on Colab)
    import urllib.request

    request = urllib.request.Request(url, headers={"User-Agent": "molaris/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        text: str = response.read().decode("utf-8", "ignore")
    return text


def fetch_moleculenet(name: str, dest_dir: str | Path = "data", *, force: bool = False) -> Path:
    """Download a MoleculeNet dataset and write ``<dest_dir>/<name>.csv``.

    Cached: an existing file is reused unless ``force``. Returns the CSV path
    ready for :func:`molaris_data.load_dataset`.
    """
    spec = dataset_spec(name)
    dest = Path(dest_dir) / f"{spec.name}.csv"
    if dest.exists() and not force:
        return dest
    text = _download_text(spec.url)
    build_smiles_target_csv(text, spec, dest)
    return dest
