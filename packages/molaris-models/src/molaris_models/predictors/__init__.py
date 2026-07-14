"""Concrete predictor backends (register themselves on import).

- :class:`DeepEnsemblePredictor` (torch) — the reference gradient backend.
- :class:`RandomForestQSAR` (sklearn) — the non-torch proof backend.
"""

from __future__ import annotations

from molaris_models.predictors.fingerprint_mlp import DeepEnsemblePredictor, FingerprintMLP
from molaris_models.predictors.random_forest import RandomForestQSAR
from molaris_models.predictors.smiles_transformer import SmilesTransformer

__all__ = ["DeepEnsemblePredictor", "FingerprintMLP", "RandomForestQSAR", "SmilesTransformer"]
