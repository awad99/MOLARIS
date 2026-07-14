"""The ``Model`` contract every backend implements.

Callers depend only on this ABC — never on a concrete class or a tensor shape.
A model declares *what* it is (task, family, training kind, its featurizer) and
knows how to predict *with uncertainty* (N-2), serialize itself, and report its
size. How it *trains* is expressed through two capability protocols
(:class:`GradientTrainable` / :class:`BatchTrainable`) so a single, generic
:class:`~molaris_train.Trainer` can drive gradient backends (torch) and
closed-form backends (sklearn) alike without special-casing either.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from molaris_chem import Molecule
from molaris_core.types import Prediction
from molaris_models.featurizers.base import Batch, Featurizer

if TYPE_CHECKING:  # pragma: no cover
    import torch
    from numpy.typing import NDArray

__all__ = [
    "BatchTrainable",
    "Family",
    "GradientTrainable",
    "Model",
    "ModelMetadata",
    "Task",
    "TrainingKind",
]


class Task(StrEnum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"
    GENERATION = "generation"


class Family(StrEnum):
    PREDICTOR = "predictor"
    GENERATOR = "generator"


class TrainingKind(StrEnum):
    #: Trained by a gradient loop (the Trainer owns optimization + task-module loss).
    GRADIENT = "gradient"
    #: Trained in a single closed-form call the model performs itself (e.g. sklearn).
    BATCH = "batch"


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Declarative, backend-independent description of a model."""

    name: str
    task: Task
    family: Family
    training_kind: TrainingKind
    featurizer_key: str
    extra: dict[str, Any] = field(default_factory=dict)


class Model(ABC):
    """The universal model contract."""

    @property
    @abstractmethod
    def metadata(self) -> ModelMetadata:
        """Declarative metadata (task/family/training-kind/featurizer)."""

    @property
    @abstractmethod
    def featurizer(self) -> Featurizer:
        """The featurizer this model's inputs must flow through."""

    @abstractmethod
    def predict_with_uncertainty(self, batch: Batch) -> list[Prediction[float]]:
        """Predict, returning one uncertainty-bearing :class:`Prediction` per input."""

    @abstractmethod
    def num_parameters(self) -> int:
        """Number of learnable parameters (0 is valid for some backends)."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist the model to ``path`` (a directory)."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> Model:
        """Reconstruct a model previously written by :meth:`save`."""

    # -- convenience (backend-independent) --------------------------------- #
    def predict_molecules(self, molecules: Sequence[Molecule]) -> list[Prediction[float]]:
        """Featurize + collate + predict for a list of molecules."""
        batch = self.featurizer.featurize_batch(molecules)
        return self.predict_with_uncertainty(batch)

    def summary(self) -> str:
        md = self.metadata
        return (
            f"{md.name} [{md.family}/{md.task}] "
            f"training={md.training_kind} params={self.num_parameters()} "
            f"featurizer={md.featurizer_key}"
        )


@runtime_checkable
class GradientTrainable(Protocol):
    """A model trained by an external gradient loop.

    ``train_forward`` returns a ``(members, batch)`` tensor — one row per ensemble
    member (a single-point model reports one member) — so a task-module can score
    every member with one loss expression, uniformly.
    """

    def train_forward(self, batch: Batch) -> torch.Tensor: ...

    def trainable_parameters(self) -> Iterator[torch.nn.Parameter]: ...

    def set_train_mode(self, training: bool) -> None: ...


@runtime_checkable
class BatchTrainable(Protocol):
    """A model trained in a single closed-form fit over the whole training set."""

    def fit(self, features: NDArray[Any], targets: NDArray[Any], *, seed: int = 0) -> None: ...
