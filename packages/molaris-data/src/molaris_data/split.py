"""Scaffold-aware deterministic splitting and the leakage guard (R1).

A random split leaks structural information: near-identical analogues land in
both train and test, inflating metrics. ``scaffold_split`` instead partitions by
Bemis–Murcko scaffold so *whole scaffold families* go to one side. The partition
is a deterministic function of the seed (no global RNG), so the same seed always
reproduces byte-identical partitions. ``detect_leakage`` is the standing check
that no molecular identity *or* scaffold crosses the split.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass

from molaris_core.errors import ValidationError
from molaris_core.types import Seed
from molaris_data.dataset import Dataset, DatasetSplit

__all__ = ["LeakageReport", "detect_leakage", "scaffold_split"]


def _scaffold_of(dataset: Dataset, index: int) -> str:
    scaffold = dataset[index].molecule.murcko_scaffold()
    # Acyclic molecules have an empty Murcko scaffold; bucket them by identity so
    # they are never silently merged into one giant "no-scaffold" group.
    return scaffold or f"__acyclic__:{dataset[index].molecule.inchikey}"


def _rank(seed: int, scaffold: str) -> str:
    """A stable, seed-dependent ordering key for a scaffold group."""
    return hashlib.sha256(f"{seed}:{scaffold}".encode()).hexdigest()


def scaffold_split(
    dataset: Dataset,
    *,
    test_fraction: float = 0.2,
    seed: int | Seed = 0,
) -> DatasetSplit:
    """Partition ``dataset`` into train/test by scaffold, deterministically.

    Groups sharing a scaffold are assigned as a unit. Groups are visited in a
    seed-dependent but reproducible order and accumulated into the test set until
    it reaches ``test_fraction`` of the data; the remainder is train.

    Raises:
        ValidationError: for an empty dataset or a fraction outside ``(0, 1)``.
    """
    if len(dataset) == 0:
        raise ValidationError("Cannot split an empty dataset")
    if not (0.0 < test_fraction < 1.0):
        raise ValidationError(
            "test_fraction must be in (0, 1)", context={"test_fraction": test_fraction}
        )

    seed_value = int(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for i in range(len(dataset)):
        groups[_scaffold_of(dataset, i)].append(i)

    ordered_scaffolds = sorted(groups, key=lambda s: _rank(seed_value, s))
    target_test = max(1, round(test_fraction * len(dataset)))

    test_idx: list[int] = []
    train_idx: list[int] = []
    for scaffold in ordered_scaffolds:
        members = groups[scaffold]
        if len(test_idx) < target_test:
            test_idx.extend(members)
        else:
            train_idx.extend(members)

    # Guarantee both sides are non-empty (tiny fixtures / few scaffolds).
    if not train_idx:
        train_idx = [test_idx.pop()]
    train_idx.sort()
    test_idx.sort()

    return DatasetSplit(
        train=dataset.subset(train_idx, name=f"{dataset.name}:train"),
        test=dataset.subset(test_idx, name=f"{dataset.name}:test"),
        seed=seed_value,
        method="scaffold",
    )


@dataclass(frozen=True, slots=True)
class LeakageReport:
    """Result of the train/test leakage check.

    Attributes:
        clean: True iff no identity and no scaffold crosses the split.
        shared_ids: InChIKeys present in both partitions.
        shared_scaffolds: Murcko scaffolds present in both partitions.
    """

    clean: bool
    shared_ids: tuple[str, ...]
    shared_scaffolds: tuple[str, ...]


def _scaffolds(dataset: Dataset) -> set[str]:
    return {m.murcko_scaffold() for m in dataset.molecules if m.murcko_scaffold()}


def detect_leakage(split: DatasetSplit, *, raise_on_leak: bool = False) -> LeakageReport:
    """Check that no identity or scaffold is shared across ``split``.

    Raises:
        ValidationError: if ``raise_on_leak`` and any leakage is found.
    """
    train_ids = {m.inchikey for m in split.train.molecules}
    test_ids = {m.inchikey for m in split.test.molecules}
    shared_ids = tuple(sorted(train_ids & test_ids))
    shared_scaffolds = tuple(sorted(_scaffolds(split.train) & _scaffolds(split.test)))
    clean = not shared_ids and not shared_scaffolds

    if not clean and raise_on_leak:
        raise ValidationError(
            "Train/test leakage detected",
            context={"shared_ids": shared_ids, "shared_scaffolds": shared_scaffolds},
        )
    return LeakageReport(clean=clean, shared_ids=shared_ids, shared_scaffolds=shared_scaffolds)
