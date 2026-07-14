"""Content-addressed dataset value objects.

A :class:`Dataset` is an immutable, hashable handle over labeled molecules. Its
``content_hash`` is a deterministic function of the (InChIKey, target) pairs plus
the task and name — so "the same dataset" hashes identically across processes and
machines (N-3), and a :class:`DatasetSplit` can prove its partitions are stable.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from molaris_chem import Molecule
from molaris_core.errors import ValidationError
from molaris_core.types import canonical_json, sha256_hex

__all__ = ["Dataset", "DatasetSplit", "LabeledMolecule", "Task"]

Task = Literal["regression", "classification"]


@dataclass(frozen=True, slots=True)
class LabeledMolecule:
    """A standardized molecule paired with a scalar target.

    For ``classification`` the target is a 0/1 label stored as ``float``; for
    ``regression`` it is the measured property value.
    """

    molecule: Molecule
    target: float

    def __post_init__(self) -> None:
        if isinstance(self.target, bool) or not isinstance(self.target, (int, float)):
            raise ValidationError("target must be a real number", context={"target": self.target})
        object.__setattr__(self, "target", float(self.target))


@dataclass(frozen=True, slots=True)
class Dataset:
    """An immutable, content-addressed collection of labeled molecules."""

    name: str
    task: Task
    records: tuple[LabeledMolecule, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValidationError("Dataset.name must be a non-empty string")
        if self.task not in ("regression", "classification"):
            raise ValidationError("Unknown task", context={"task": self.task})
        object.__setattr__(self, "records", tuple(self.records))
        if self.task == "classification":
            for rec in self.records:
                if rec.target not in (0.0, 1.0):
                    raise ValidationError(
                        "classification targets must be 0 or 1",
                        context={
                            "target": rec.target,
                            "smiles": str(rec.molecule.canonical_smiles),
                        },
                    )

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[LabeledMolecule]:
        return iter(self.records)

    def __getitem__(self, index: int) -> LabeledMolecule:
        return self.records[index]

    @property
    def molecules(self) -> tuple[Molecule, ...]:
        return tuple(r.molecule for r in self.records)

    @property
    def targets(self) -> tuple[float, ...]:
        return tuple(r.target for r in self.records)

    @property
    def content_hash(self) -> str:
        """Deterministic identity: sorted (InChIKey, target) pairs + task + name."""
        pairs = sorted((r.molecule.inchikey, r.target) for r in self.records)
        payload = {"name": self.name, "task": self.task, "records": pairs}
        return sha256_hex(canonical_json(payload).encode())

    def subset(self, indices: Sequence[int], *, name: str | None = None) -> Dataset:
        """Return a new :class:`Dataset` over the given record indices."""
        return Dataset(
            name=name or self.name,
            task=self.task,
            records=tuple(self.records[i] for i in indices),
        )


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """A sealed train/test partition of a source dataset.

    Attributes:
        train: the training partition.
        test: the held-out partition.
        seed: the seed that produced the (deterministic) partition.
        method: how the split was produced (e.g. ``"scaffold"``).
    """

    train: Dataset
    test: Dataset
    seed: int
    method: str = "scaffold"

    @property
    def content_hash(self) -> str:
        payload = {
            "train": self.train.content_hash,
            "test": self.test.content_hash,
            "seed": self.seed,
            "method": self.method,
        }
        return sha256_hex(canonical_json(payload).encode())
