"""Tests for the task-module seam."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from molaris_core.errors import ComputeError
from molaris_core.types import UNCALIBRATED, Prediction
from molaris_models import Task
from molaris_train.tasks import (
    ClassificationModule,
    GenerationModule,
    RegressionModule,
    register_task,
    task_module_for,
)


def _preds(values: list[float]) -> list[Prediction[float]]:
    return [Prediction(value=v, uncertainty=0.1, calibration_ref=UNCALIBRATED) for v in values]


def test_regression_loss_is_zero_for_perfect() -> None:
    module = RegressionModule()
    outputs = torch.tensor([[1.0, 2.0, 3.0]])  # (members=1, batch=3)
    targets = torch.tensor([1.0, 2.0, 3.0])
    assert float(module.loss(outputs, targets)) == pytest.approx(0.0)


def test_regression_metric_rmse() -> None:
    module = RegressionModule()
    rmse = module.metric(_preds([1.0, 2.0]), np.array([2.0, 4.0]))
    assert rmse == pytest.approx(np.sqrt((1.0 + 4.0) / 2))


def test_regression_broadcasts_over_members() -> None:
    module = RegressionModule()
    outputs = torch.zeros((3, 4))  # 3 members, 4 samples
    targets = torch.ones(4)
    assert float(module.loss(outputs, targets)) == pytest.approx(1.0)


def test_classification_metric_accuracy() -> None:
    module = ClassificationModule()
    acc = module.metric(_preds([0.9, 0.1, 0.8]), np.array([1.0, 0.0, 0.0]))
    assert acc == pytest.approx(2 / 3)


def test_task_module_lookup() -> None:
    assert isinstance(task_module_for(Task.REGRESSION), RegressionModule)
    assert isinstance(task_module_for(Task.CLASSIFICATION), ClassificationModule)


def test_generation_module_is_deferred() -> None:
    module = GenerationModule()
    with pytest.raises(ComputeError):
        module.loss(torch.zeros((1, 1)), torch.zeros(1))


def test_register_custom_task_is_additive() -> None:
    class MyModule(RegressionModule):
        metric_name = "custom"

    # Register under a throwaway task value, then restore.
    saved = task_module_for(Task.REGRESSION)
    register_task(Task.REGRESSION, MyModule)
    try:
        assert task_module_for(Task.REGRESSION).metric_name == "custom"
    finally:
        register_task(Task.REGRESSION, type(saved))
