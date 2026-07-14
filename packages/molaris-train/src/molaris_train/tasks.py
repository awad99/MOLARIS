"""Task modules — the objective seam.

A task module owns the *loss* and the *validation metric* for a training
objective. The Trainer selects one by ``model.task`` from a small registry, so a
genuinely new objective (e.g. a diffusion denoising loss) is added as a
*registered task module* — additive, never an edit to the Trainer or its public
signature. Model *backbones* are orthogonal: swapping a backbone changes nothing
here.

Gradient models present per-member outputs shaped ``(members, batch)``; a task
module scores every member with one loss expression by broadcasting the targets.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import nn

from molaris_core.errors import ComputeError
from molaris_core.types import Prediction
from molaris_models import Task

__all__ = [
    "ClassificationModule",
    "GenerationModule",
    "RegressionModule",
    "TaskModule",
    "register_task",
    "task_module_for",
]


class TaskModule(ABC):
    """Loss + validation metric for one training objective."""

    task: Task
    metric_name: str
    metric_mode: str  # "min" or "max"

    @abstractmethod
    def loss(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Scalar training loss for ``(members, batch)`` outputs vs ``(batch,)`` targets."""

    @abstractmethod
    def metric(self, predictions: Sequence[Prediction[float]], targets: np.ndarray) -> float:
        """A single validation metric from predicted values vs targets."""

    @staticmethod
    def _broadcast(targets: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
        return targets.unsqueeze(0).expand_as(outputs)


class RegressionModule(TaskModule):
    task = Task.REGRESSION
    metric_name = "rmse"
    metric_mode = "min"

    def loss(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return nn.functional.mse_loss(outputs, self._broadcast(targets, outputs))

    def metric(self, predictions: Sequence[Prediction[float]], targets: np.ndarray) -> float:
        preds = np.array([p.value for p in predictions], dtype=np.float64)
        return float(np.sqrt(np.mean((preds - targets) ** 2)))


class ClassificationModule(TaskModule):
    task = Task.CLASSIFICATION
    metric_name = "accuracy"
    metric_mode = "max"

    def loss(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return nn.functional.binary_cross_entropy_with_logits(
            outputs, self._broadcast(targets, outputs)
        )

    def metric(self, predictions: Sequence[Prediction[float]], targets: np.ndarray) -> float:
        preds = np.array([1.0 if p.value >= 0.5 else 0.0 for p in predictions])
        return float(np.mean(preds == targets))


class GenerationModule(TaskModule):
    """Seam for learned generators (denoising / likelihood losses) — deferred."""

    task = Task.GENERATION
    metric_name = "loss"
    metric_mode = "min"

    def loss(
        self, outputs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:  # pragma: no cover
        raise ComputeError("GenerationModule is a deferred seam; no learned generator yet")

    def metric(  # pragma: no cover
        self, predictions: Sequence[Prediction[float]], targets: np.ndarray
    ) -> float:
        raise ComputeError("GenerationModule is a deferred seam; no learned generator yet")


_TASK_MODULES: dict[Task, Callable[[], TaskModule]] = {
    Task.REGRESSION: RegressionModule,
    Task.CLASSIFICATION: ClassificationModule,
    Task.GENERATION: GenerationModule,
}


def register_task(task: Task, factory: Callable[[], TaskModule]) -> None:
    """Register (or override) the task module for ``task`` — additive extension."""
    _TASK_MODULES[task] = factory


def task_module_for(task: Task) -> TaskModule:
    """Build the task module registered for ``task``."""
    if task not in _TASK_MODULES:
        raise ComputeError("No task module registered", context={"task": str(task)})
    return _TASK_MODULES[task]()
