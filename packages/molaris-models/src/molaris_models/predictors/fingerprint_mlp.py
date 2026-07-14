"""FingerprintMLP + deep-ensemble predictor (the reference torch backend).

Uncertainty is *structural*: an ensemble of independently-initialized MLPs (with
optional MC-dropout) yields a predictive mean and a spread. ``predict_with_
uncertainty`` therefore always returns :class:`Prediction`s with a real,
non-negative uncertainty (N-2) — there is no bare-scalar path. This is a
``GradientTrainable`` backend: the external Trainer owns the optimization loop.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from molaris_chem import FeatureSpec
from molaris_core.errors import ComputeError
from molaris_core.types import UNCALIBRATED, Prediction
from molaris_models.base import Family, Model, ModelMetadata, Task, TrainingKind
from molaris_models.featurizers import FeatureBatch, FingerprintFeaturizer
from molaris_models.featurizers.base import Batch
from molaris_models.registry import ModelRegistry

__all__ = ["DeepEnsemblePredictor", "FingerprintMLP"]


class FingerprintMLP(nn.Module):
    """A small dropout-regularized MLP mapping a fingerprint to one scalar output."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DeepEnsemblePredictor(Model):
    """A deep ensemble of :class:`FingerprintMLP`s with built-in uncertainty."""

    def __init__(
        self,
        *,
        input_dim: int,
        task: Task = Task.REGRESSION,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        n_members: int = 3,
        mc_dropout_samples: int = 1,
        seed: int = 0,
        feature_spec: FeatureSpec | None = None,
        name: str = "fingerprint-mlp",
    ) -> None:
        if task not in (Task.REGRESSION, Task.CLASSIFICATION):
            raise ComputeError(
                "DeepEnsemblePredictor supports regression/classification only",
                context={"task": str(task)},
            )
        if n_members < 1:
            raise ComputeError("n_members must be >= 1", context={"n_members": n_members})
        self._input_dim = input_dim
        self._task = Task(task)
        self._hidden_dim = hidden_dim
        self._dropout = dropout
        self._n_members = n_members
        self._mc_samples = max(1, mc_dropout_samples)
        self._seed = seed
        self._name = name
        self._featurizer = FingerprintFeaturizer(feature_spec or FeatureSpec(n_bits=input_dim))

        members = []
        for i in range(n_members):
            torch.manual_seed(seed + i)  # deterministic, per-member init
            members.append(FingerprintMLP(input_dim, hidden_dim, dropout))
        self._net = nn.ModuleList(members)
        self._net.eval()

    # -- Model contract ----------------------------------------------------- #
    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name=self._name,
            task=self._task,
            family=Family.PREDICTOR,
            training_kind=TrainingKind.GRADIENT,
            featurizer_key=self._featurizer.spec_key,
            extra={"n_members": self._n_members, "hidden_dim": self._hidden_dim},
        )

    @property
    def featurizer(self) -> FingerprintFeaturizer:
        return self._featurizer

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self._net.parameters()))

    # -- gradient-training capability --------------------------------------- #
    def _features_tensor(self, batch: Batch) -> torch.Tensor:
        if not isinstance(batch, FeatureBatch):
            raise ComputeError(
                "DeepEnsemblePredictor requires a FeatureBatch",
                context={"got": type(batch).__name__},
            )
        return torch.from_numpy(np.ascontiguousarray(batch.features)).float()

    def train_forward(self, batch: Batch) -> torch.Tensor:
        """Return raw per-member outputs, shape ``(n_members, batch)``."""
        x = self._features_tensor(batch)
        return torch.stack([member(x) for member in self._net], dim=0)

    def trainable_parameters(self) -> Iterator[nn.Parameter]:
        params: Iterator[nn.Parameter] = self._net.parameters()
        return params

    def set_train_mode(self, training: bool) -> None:
        self._net.train(training)

    # -- prediction with uncertainty (N-2) ---------------------------------- #
    def _member_outputs(self, x: torch.Tensor) -> torch.Tensor:
        """Collect ``(samples, batch)`` outputs across members and MC-dropout draws."""
        rows: list[torch.Tensor] = []
        use_dropout = self._mc_samples > 1
        self._net.train(use_dropout)
        with torch.no_grad():
            for member in self._net:
                for _ in range(self._mc_samples):
                    rows.append(member(x))
        self._net.eval()
        return torch.stack(rows, dim=0)

    def predict_with_uncertainty(self, batch: Batch) -> list[Prediction[float]]:
        x = self._features_tensor(batch)
        if x.shape[0] == 0:
            return []
        raw = self._member_outputs(x)  # (samples, N)
        if self._task == Task.CLASSIFICATION:
            raw = torch.sigmoid(raw)
        mean = raw.mean(dim=0).cpu().numpy()
        # ddof=0 std; a single sample yields 0 uncertainty (valid, non-negative).
        std = raw.std(dim=0, unbiased=False).cpu().numpy()
        return [
            Prediction(
                value=float(mean[i]),
                uncertainty=float(std[i]),
                calibration_ref=UNCALIBRATED,
                extra={"task": str(self._task), "n_samples": int(raw.shape[0])},
            )
            for i in range(mean.shape[0])
        ]

    # -- serialization ------------------------------------------------------ #
    def _config(self) -> dict[str, object]:
        return {
            "input_dim": self._input_dim,
            "task": str(self._task),
            "hidden_dim": self._hidden_dim,
            "dropout": self._dropout,
            "n_members": self._n_members,
            "mc_dropout_samples": self._mc_samples,
            "seed": self._seed,
            "name": self._name,
            "feature_spec": {
                "kind": self._featurizer.spec.kind,
                "n_bits": self._featurizer.spec.n_bits,
                "radius": self._featurizer.spec.radius,
            },
        }

    def save(self, path: str | Path) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(
            json.dumps(self._config(), indent=2), encoding="utf-8"
        )
        torch.save(self._net.state_dict(), directory / "weights.pt")

    @classmethod
    def load(cls, path: str | Path) -> DeepEnsemblePredictor:
        directory = Path(path)
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        spec = cfg.pop("feature_spec")
        model = cls(
            input_dim=cfg["input_dim"],
            task=Task(cfg["task"]),
            hidden_dim=cfg["hidden_dim"],
            dropout=cfg["dropout"],
            n_members=cfg["n_members"],
            mc_dropout_samples=cfg["mc_dropout_samples"],
            seed=cfg["seed"],
            feature_spec=FeatureSpec(
                kind=spec["kind"], n_bits=spec["n_bits"], radius=spec["radius"]
            ),
            name=cfg["name"],
        )
        state = torch.load(directory / "weights.pt", weights_only=True)
        model._net.load_state_dict(state)
        model._net.eval()
        return model


@ModelRegistry.register("fingerprint-mlp")
def _build_fingerprint_mlp(**cfg: Any) -> DeepEnsemblePredictor:
    """Registry builder — selectable by config alone."""
    task = cfg.get("task", "regression")
    return DeepEnsemblePredictor(
        input_dim=int(cfg.get("input_dim", 2048)),
        task=task if isinstance(task, Task) else Task(task),
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        dropout=float(cfg.get("dropout", 0.1)),
        n_members=int(cfg.get("n_members", 3)),
        mc_dropout_samples=int(cfg.get("mc_dropout_samples", 1)),
        seed=int(cfg.get("seed", 0)),
    )
