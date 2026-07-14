"""molaris-train — the architecture-agnostic training pipeline.

One :class:`Trainer` drives every backend: it builds its loader from the model's
featurizer and picks a task module by the model's task. New backbones need no
trainer change; new objectives are registered task modules.
"""

from __future__ import annotations

from molaris_train.callbacks import (
    Callback,
    EarlyStopping,
    EpochRecord,
    LRMonitor,
    ModelCheckpoint,
    TrackingCallback,
)
from molaris_train.tasks import (
    ClassificationModule,
    GenerationModule,
    RegressionModule,
    TaskModule,
    register_task,
    task_module_for,
)
from molaris_train.trainer import TrainConfig, Trainer, TrainResult

__version__ = "0.1.0"

__all__ = [
    "Callback",
    "ClassificationModule",
    "EarlyStopping",
    "EpochRecord",
    "GenerationModule",
    "LRMonitor",
    "ModelCheckpoint",
    "RegressionModule",
    "TaskModule",
    "TrackingCallback",
    "TrainConfig",
    "TrainResult",
    "Trainer",
    "__version__",
    "register_task",
    "task_module_for",
]
