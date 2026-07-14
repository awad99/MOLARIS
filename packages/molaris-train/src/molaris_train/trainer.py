"""The architecture-agnostic Trainer.

``Trainer.fit`` builds its loader from ``model.featurizer`` (never hardcoding an
input representation) and selects a task module by ``model.task``. It drives two
training kinds through one public API:

- **gradient** backends (torch): an optimizer loop whose loss comes from the task
  module; supports minibatching, early stopping, checkpointing, and *resume*.
- **batch** backends (sklearn): a single closed-form ``fit`` call.

A new *backbone* needs zero changes here; a new *objective* is a registered task
module; a new *training paradigm* is one new private ``_fit_*`` branch — never an
edit to ``fit``'s signature.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from molaris_core.device import resolve_device
from molaris_core.errors import ComputeError
from molaris_data import Dataset
from molaris_models import BatchTrainable, FeatureBatch, GradientTrainable, Model
from molaris_train.callbacks import Callback, EpochRecord
from molaris_train.tasks import TaskModule, task_module_for

__all__ = ["TrainConfig", "TrainResult", "Trainer"]


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters for a training run."""

    epochs: int = 50
    lr: float = 1e-3
    batch_size: int = 32
    weight_decay: float = 0.0
    seed: int = 0
    patience: int = 10
    device: str = "cpu"
    checkpoint_dir: str | None = None


@dataclass(slots=True)
class TrainResult:
    """The outcome of a training run."""

    model: Model
    history: list[EpochRecord]
    monitor: str
    best_metric: float
    best_epoch: int
    checkpoint_path: Path | None = field(default=None)


class Trainer:
    """Drives training for any :class:`Model`, dispatching by training kind."""

    def __init__(
        self, config: TrainConfig | None = None, callbacks: Sequence[Callback] | None = None
    ) -> None:
        self.config = config or TrainConfig()
        self.callbacks: list[Callback] = list(callbacks or [])
        # Mutable per-run state (read by callbacks).
        self.model: Model | None = None
        self.should_stop = False
        self.improved = False
        self.best_metric: float | None = None
        self.best_epoch = -1
        self._task: TaskModule | None = None

    # -- public API --------------------------------------------------------- #
    def fit(
        self,
        model: Model,
        train: Dataset,
        *,
        val: Dataset | None = None,
        resume_from: str | Path | None = None,
    ) -> TrainResult:
        """Train ``model`` on ``train``, optionally validating on ``val``."""
        self.model = model
        self.should_stop = False
        self.improved = False
        self.best_metric = None
        self.best_epoch = -1
        self._task = task_module_for(model.metadata.task)

        for cb in self.callbacks:
            cb.on_train_start(self)

        if isinstance(model, GradientTrainable):
            result = self._fit_gradient(model, train, val, resume_from)
        elif isinstance(model, BatchTrainable):
            if resume_from is not None:
                raise ComputeError("Batch-trained backends do not support resume")
            result = self._fit_batch(model, train, val)
        else:  # pragma: no cover - defensive
            raise ComputeError(
                "Model supports neither gradient nor batch training",
                context={"model": model.metadata.name},
            )

        for cb in self.callbacks:
            cb.on_train_end(self)
        return result

    def resume(
        self,
        checkpoint_dir: str | Path,
        model: Model,
        train: Dataset,
        *,
        val: Dataset | None = None,
    ) -> TrainResult:
        """Continue a gradient run from a checkpoint written by a previous ``fit``."""
        return self.fit(model, train, val=val, resume_from=checkpoint_dir)

    # -- helpers ------------------------------------------------------------ #
    def _update_best(self, value: float, mode: str, epoch: int) -> None:
        if self.best_metric is None:
            better = True
        elif mode == "min":
            better = value < self.best_metric
        else:
            better = value > self.best_metric
        self.improved = better
        if better:
            self.best_metric = value
            self.best_epoch = epoch

    def _evaluate(self, model: Model, dataset: Dataset, task: TaskModule) -> float:
        preds = model.predict_molecules(dataset.molecules)
        return task.metric(preds, np.asarray(dataset.targets, dtype=np.float64))

    # -- gradient path ------------------------------------------------------ #
    def _fit_gradient(
        self, model: Model, train: Dataset, val: Dataset | None, resume_from: str | Path | None
    ) -> TrainResult:
        assert isinstance(model, GradientTrainable)
        task = self._task
        assert task is not None
        cfg = self.config
        resolve_device(cfg.device)  # validate device request (cpu now)

        torch.manual_seed(cfg.seed)
        generator = torch.Generator()
        generator.manual_seed(cfg.seed)

        # Build the loader from the model's featurizer — once; reused per epoch.
        reps = [model.featurizer.featurize(m) for m in train.molecules]
        targets = torch.tensor(train.targets, dtype=torch.float32)
        n = len(train)

        # If resuming, reload weights BEFORE building the optimizer so the
        # optimizer binds to the restored parameters (not stale ones).
        start_epoch = 0
        saved_optimizer_state: dict[str, object] | None = None
        if resume_from is not None:
            start_epoch, saved_optimizer_state = self._load_checkpoint(
                Path(resume_from), model, generator
            )

        optimizer = torch.optim.Adam(
            model.trainable_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        if saved_optimizer_state is not None:
            optimizer.load_state_dict(saved_optimizer_state)

        history: list[EpochRecord] = []
        eval_ds = val or train

        for epoch in range(start_epoch, cfg.epochs):
            model.set_train_mode(True)
            perm = torch.randperm(n, generator=generator).tolist()
            epoch_loss = 0.0
            for begin in range(0, n, cfg.batch_size):
                idx = perm[begin : begin + cfg.batch_size]
                batch = model.featurizer.collate([reps[i] for i in idx])
                outputs = model.train_forward(batch)
                loss = task.loss(outputs, targets[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach()) * len(idx)
            epoch_loss /= max(1, n)

            metric_value = self._evaluate(model, eval_ds, task)
            self._update_best(metric_value, task.metric_mode, epoch)
            record = EpochRecord(
                epoch=epoch,
                train_loss=epoch_loss,
                monitor=task.metric_name,
                monitor_value=metric_value,
                lr=cfg.lr,
                metrics={task.metric_name: metric_value, "train_loss": epoch_loss},
            )
            history.append(record)
            for cb in self.callbacks:
                cb.on_epoch_end(self, record)
            if self.should_stop:
                break

        checkpoint_path: Path | None = None
        if cfg.checkpoint_dir is not None:
            checkpoint_path = self._save_checkpoint(
                Path(cfg.checkpoint_dir),
                model,
                optimizer,
                generator,
                epochs_completed=history[-1].epoch + 1 if history else start_epoch,
            )

        return TrainResult(
            model=model,
            history=history,
            monitor=task.metric_name,
            best_metric=self.best_metric if self.best_metric is not None else float("nan"),
            best_epoch=self.best_epoch,
            checkpoint_path=checkpoint_path,
        )

    # -- batch path --------------------------------------------------------- #
    def _fit_batch(self, model: Model, train: Dataset, val: Dataset | None) -> TrainResult:
        assert isinstance(model, BatchTrainable)
        task = self._task
        assert task is not None
        batch = model.featurizer.featurize_batch(train.molecules)
        if not isinstance(batch, FeatureBatch):
            raise ComputeError(
                "Batch-trained backends require a dense FeatureBatch featurizer",
                context={"got": type(batch).__name__},
            )
        model.fit(
            batch.features, np.asarray(train.targets, dtype=np.float64), seed=self.config.seed
        )

        eval_ds = val or train
        metric_value = self._evaluate(model, eval_ds, task)
        self._update_best(metric_value, task.metric_mode, 0)
        record = EpochRecord(
            epoch=0,
            train_loss=0.0,
            monitor=task.metric_name,
            monitor_value=metric_value,
            lr=0.0,
            metrics={task.metric_name: metric_value},
        )
        for cb in self.callbacks:
            cb.on_epoch_end(self, record)
        return TrainResult(
            model=model,
            history=[record],
            monitor=task.metric_name,
            best_metric=metric_value,
            best_epoch=0,
        )

    # -- checkpointing ------------------------------------------------------ #
    def _save_checkpoint(
        self,
        directory: Path,
        model: Model,
        optimizer: torch.optim.Optimizer,
        generator: torch.Generator,
        *,
        epochs_completed: int,
    ) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        model.save(directory / "model")
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "epochs_completed": epochs_completed,
                "torch_rng": torch.get_rng_state(),
                "generator_rng": generator.get_state(),
                "best_metric": self.best_metric,
                "best_epoch": self.best_epoch,
            },
            directory / "trainer.pt",
        )
        return directory

    def _load_checkpoint(
        self,
        directory: Path,
        model: Model,
        generator: torch.Generator,
    ) -> tuple[int, dict[str, object]]:
        """Restore model weights + RNG + meta; return (start_epoch, optimizer_state)."""
        state = torch.load(directory / "trainer.pt", weights_only=False)
        # Reload weights in place from the saved model directory.
        reloaded = type(model).load(directory / "model")
        model.__dict__.update(reloaded.__dict__)
        torch.set_rng_state(state["torch_rng"])
        generator.set_state(state["generator_rng"])
        self.best_metric = state["best_metric"]
        self.best_epoch = state["best_epoch"]
        return int(state["epochs_completed"]), state["optimizer"]
