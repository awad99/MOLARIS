"""Tests for training callbacks."""

from __future__ import annotations

from pathlib import Path

from molaris_data.dataset import Dataset
from molaris_models import DeepEnsemblePredictor, ModelRegistry
from molaris_train import LRMonitor, ModelCheckpoint, TrackingCallback, TrainConfig, Trainer


class _FakeRun:
    def __init__(self) -> None:
        self.logged: list[tuple[str, float]] = []

    def log_metric(self, key: str, value: float) -> None:
        self.logged.append((key, value))


def test_lr_monitor_records_each_epoch(reg_dataset: Dataset) -> None:
    monitor = LRMonitor()
    model = ModelRegistry.build("fingerprint-mlp", {"input_dim": 128, "n_members": 1, "seed": 0})
    result = Trainer(TrainConfig(epochs=5, lr=1e-2, batch_size=6, seed=0), callbacks=[monitor]).fit(
        model, reg_dataset
    )
    assert len(monitor.lrs) == len(result.history)
    assert all(lr == 1e-2 for lr in monitor.lrs)


def test_model_checkpoint_saves_loadable_best(reg_dataset: Dataset, tmp_path: Path) -> None:
    checkpoint = ModelCheckpoint(tmp_path)
    model = ModelRegistry.build("fingerprint-mlp", {"input_dim": 128, "n_members": 1, "seed": 0})
    Trainer(TrainConfig(epochs=6, lr=5e-3, batch_size=6, seed=0), callbacks=[checkpoint]).fit(
        model, reg_dataset
    )
    assert checkpoint.best_path is not None
    reloaded = DeepEnsemblePredictor.load(checkpoint.best_path)
    assert reloaded.num_parameters() == model.num_parameters()


def test_tracking_callback_logs_metrics(reg_dataset: Dataset) -> None:
    run = _FakeRun()
    model = ModelRegistry.build("fingerprint-mlp", {"input_dim": 128, "n_members": 1, "seed": 0})
    Trainer(
        TrainConfig(epochs=3, lr=5e-3, batch_size=6, seed=0), callbacks=[TrackingCallback(run)]
    ).fit(model, reg_dataset)
    keys = {k for k, _ in run.logged}
    assert "train_loss" in keys
    assert "rmse" in keys
