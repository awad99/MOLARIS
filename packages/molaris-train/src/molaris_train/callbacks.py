"""Training callbacks: early stopping, checkpointing, LR monitoring, tracking.

Callbacks observe the training loop through a tiny set of hooks and read the
per-epoch :class:`EpochRecord`. The Trainer decides whether an epoch *improved*
the monitored metric and exposes that; callbacks act on it (stop, checkpoint,
log) without re-implementing the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from molaris_train.trainer import Trainer

__all__ = [
    "Callback",
    "EarlyStopping",
    "EpochRecord",
    "LRMonitor",
    "ModelCheckpoint",
    "TrackingCallback",
]


@dataclass(slots=True)
class EpochRecord:
    """Metrics for a single epoch."""

    epoch: int
    train_loss: float
    monitor: str
    monitor_value: float
    lr: float
    metrics: dict[str, float] = field(default_factory=dict)


class Callback:
    """No-op base: subclasses override the hooks they care about."""

    def on_train_start(self, trainer: Trainer) -> None: ...

    def on_epoch_end(self, trainer: Trainer, record: EpochRecord) -> None: ...

    def on_train_end(self, trainer: Trainer) -> None: ...


class EarlyStopping(Callback):
    """Stop training after ``patience`` epochs without improvement."""

    def __init__(self, patience: int = 10) -> None:
        self.patience = patience
        self._since_improved = 0

    def on_epoch_end(self, trainer: Trainer, record: EpochRecord) -> None:
        self._since_improved = 0 if trainer.improved else self._since_improved + 1
        if self._since_improved >= self.patience:
            trainer.should_stop = True


class ModelCheckpoint(Callback):
    """Persist the model each time the monitored metric improves."""

    def __init__(self, dirpath: str | Path, *, save_best_only: bool = True) -> None:
        self.dirpath = Path(dirpath)
        self.save_best_only = save_best_only
        self.best_path: Path | None = None

    def on_epoch_end(self, trainer: Trainer, record: EpochRecord) -> None:
        if self.save_best_only and not trainer.improved:
            return
        assert trainer.model is not None  # set by Trainer.fit before callbacks run
        target = self.dirpath / "best"
        trainer.model.save(target)
        self.best_path = target


class LRMonitor(Callback):
    """Record the learning rate seen each epoch."""

    def __init__(self) -> None:
        self.lrs: list[float] = []

    def on_epoch_end(self, trainer: Trainer, record: EpochRecord) -> None:
        self.lrs.append(record.lr)


class TrackingCallback(Callback):
    """Log per-epoch metrics to a tracking :class:`~molaris_tracking.Run`."""

    def __init__(self, run: object) -> None:
        self._run = run

    def on_epoch_end(self, trainer: Trainer, record: EpochRecord) -> None:
        log_metric = getattr(self._run, "log_metric", None)
        if log_metric is None:  # pragma: no cover - defensive
            return
        log_metric("train_loss", record.train_loss)
        log_metric(record.monitor, record.monitor_value)
