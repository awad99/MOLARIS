"""molaris-models — the backend-agnostic model layer.

Three seams make new architectures plug in without touching the pipeline:

- the :class:`Model` contract (callers depend only on this ABC),
- the :class:`Featurizer` protocol (decouples input representation), and
- the :class:`ModelRegistry` (config-driven build; register by name).

Importing this package registers the reference backends (``fingerprint-mlp`` and
``random-forest-qsar``) so they are immediately buildable by name.
"""

from __future__ import annotations

from molaris_models.base import (
    BatchTrainable,
    Family,
    GradientTrainable,
    Model,
    ModelMetadata,
    Task,
    TrainingKind,
)
from molaris_models.featurizers import (
    Batch,
    FeatureBatch,
    Featurizer,
    FingerprintFeaturizer,
    TokenBatch,
    TokenFeaturizer,
)
from molaris_models.predictors import (
    DeepEnsemblePredictor,
    FingerprintMLP,
    RandomForestQSAR,
    SmilesTransformer,
)
from molaris_models.registry import ModelRegistry

__version__ = "0.1.0"

__all__ = [
    "Batch",
    "BatchTrainable",
    "DeepEnsemblePredictor",
    "Family",
    "FeatureBatch",
    "Featurizer",
    "FingerprintFeaturizer",
    "FingerprintMLP",
    "GradientTrainable",
    "Model",
    "ModelMetadata",
    "ModelRegistry",
    "RandomForestQSAR",
    "SmilesTransformer",
    "Task",
    "TokenBatch",
    "TokenFeaturizer",
    "TrainingKind",
    "__version__",
]
