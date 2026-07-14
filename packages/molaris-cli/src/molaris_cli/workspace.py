"""On-disk workspace so the individual CLI subcommands can chain.

``molaris data`` writes a split; ``molaris train`` reads it and writes a model;
``molaris generate`` reads the model and writes candidates; ``molaris report``
renders them. Molecules persist as their canonical SMILES and are re-standardized
on load (idempotent), so only valid molecules ever round-trip (N-4).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from molaris_chem import standardize
from molaris_core.errors import RegistryError
from molaris_data.dataset import Dataset, DatasetSplit, LabeledMolecule, Task
from molaris_generate import CandidateMolecule
from molaris_models import DeepEnsemblePredictor, Model, RandomForestQSAR, SmilesTransformer

__all__ = ["Workspace"]

_LOADERS: dict[str, type[Model]] = {
    "fingerprint-mlp": DeepEnsemblePredictor,
    "random-forest-qsar": RandomForestQSAR,
    "smiles-transformer": SmilesTransformer,
}


class Workspace:
    """A directory holding the split, model, candidates, and reports."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def model_dir(self) -> Path:
        return self.root / "model"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    # -- split -------------------------------------------------------------- #
    def _write_dataset(self, dataset: Dataset, path: Path) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["smiles", "target"])
            for record in dataset:
                writer.writerow([str(record.molecule.canonical_smiles), record.target])

    def save_split(self, split: DatasetSplit, *, task: Task, name: str) -> None:
        self._write_dataset(split.train, self.root / "train.csv")
        self._write_dataset(split.test, self.root / "test.csv")
        (self.root / "split_meta.json").write_text(
            json.dumps(
                {
                    "task": task,
                    "name": name,
                    "seed": split.seed,
                    "method": split.method,
                    "train_hash": split.train.content_hash,
                    "test_hash": split.test.content_hash,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _read_dataset(self, path: Path, task: Task, name: str) -> Dataset:
        records: list[LabeledMolecule] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                records.append(
                    LabeledMolecule(
                        molecule=standardize(row["smiles"]), target=float(row["target"])
                    )
                )
        return Dataset(name=name, task=task, records=tuple(records))

    def load_split(self) -> DatasetSplit:
        meta_path = self.root / "split_meta.json"
        if not meta_path.exists():
            raise RegistryError("No split in workspace; run `molaris data` first")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        task: Task = meta["task"]
        train = self._read_dataset(self.root / "train.csv", task, f"{meta['name']}:train")
        test = self._read_dataset(self.root / "test.csv", task, f"{meta['name']}:test")
        return DatasetSplit(
            train=train, test=test, seed=int(meta["seed"]), method=meta.get("method", "scaffold")
        )

    @property
    def split_meta(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(
            (self.root / "split_meta.json").read_text(encoding="utf-8")
        )
        return data

    # -- model -------------------------------------------------------------- #
    def save_model(self, model: Model) -> None:
        model.save(self.model_dir)
        (self.root / "model_meta.json").write_text(
            json.dumps(
                {"model_name": model.metadata.name, "task": str(model.metadata.task)}, indent=2
            ),
            encoding="utf-8",
        )

    def load_model(self) -> Model:
        meta_path = self.root / "model_meta.json"
        if not meta_path.exists():
            raise RegistryError("No model in workspace; run `molaris train` first")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        loader = _LOADERS.get(meta["model_name"])
        if loader is None:
            raise RegistryError(
                "Unknown model backend in workspace", context={"model_name": meta["model_name"]}
            )
        return loader.load(self.model_dir)

    # -- candidates --------------------------------------------------------- #
    def save_candidates(self, candidates: list[CandidateMolecule]) -> None:
        (self.root / "candidates.json").write_text(
            json.dumps([c.to_dict() for c in candidates], indent=2), encoding="utf-8"
        )

    def load_candidate_dicts(self) -> list[dict[str, Any]]:
        path = self.root / "candidates.json"
        if not path.exists():
            raise RegistryError("No candidates in workspace; run `molaris generate` first")
        data: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        return data
