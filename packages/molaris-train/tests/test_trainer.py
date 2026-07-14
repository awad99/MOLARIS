"""Trainer tests, including the backend-swap seam proof."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from molaris_chem import Molecule
from molaris_core.types import UNCALIBRATED, Prediction
from molaris_data.dataset import Dataset
from molaris_models import ModelRegistry
from molaris_models.base import Family, Model, ModelMetadata, Task, TrainingKind
from molaris_models.featurizers.base import Batch, Featurizer
from molaris_train import EarlyStopping, TrainConfig, Trainer


# ---- a deliberately GRAPH-shaped fake backend (different featurizer + batch) ---
class GraphBatch(Batch):
    def __init__(self, features: torch.Tensor) -> None:
        self.node_features = features  # (N, F) — NOT a FeatureBatch

    @property
    def size(self) -> int:
        return int(self.node_features.shape[0])


class GraphFeaturizer(Featurizer):
    """A tiny 'graph descriptor' featurizer — a distinct representation seam."""

    @property
    def spec_key(self) -> str:
        return "graph-descriptor:v1"

    @property
    def dim(self) -> int:
        return 4

    def featurize(self, molecule: Molecule) -> np.ndarray:
        mol = molecule.rdkit_mol
        return np.array(
            [
                mol.GetNumAtoms(),
                mol.GetNumBonds(),
                mol.GetRingInfo().NumRings(),
                molecule.num_atoms / 10.0,
            ],
            dtype=np.float32,
        )

    def collate(self, representations: Sequence[object]) -> GraphBatch:
        arr = np.stack([np.asarray(r, dtype=np.float32) for r in representations], axis=0)
        return GraphBatch(torch.from_numpy(arr))


class FakeGraphModel(Model):
    """A minimal gradient model over the graph featurizer (backbone swap)."""

    def __init__(self, seed: int = 0) -> None:
        torch.manual_seed(seed)
        self._featurizer = GraphFeaturizer()
        self._net = nn.Linear(4, 1)

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            "fake-graph",
            Task.REGRESSION,
            Family.PREDICTOR,
            TrainingKind.GRADIENT,
            self._featurizer.spec_key,
        )

    @property
    def featurizer(self) -> GraphFeaturizer:
        return self._featurizer

    def train_forward(self, batch: Batch) -> torch.Tensor:
        assert isinstance(batch, GraphBatch)
        return self._net(batch.node_features).squeeze(-1).unsqueeze(0)  # (1, N)

    def trainable_parameters(self) -> Iterator[nn.Parameter]:
        return self._net.parameters()

    def set_train_mode(self, training: bool) -> None:
        self._net.train(training)

    def predict_with_uncertainty(self, batch: Batch) -> list[Prediction[float]]:
        assert isinstance(batch, GraphBatch)
        with torch.no_grad():
            out = self._net(batch.node_features).squeeze(-1).numpy()
        return [
            Prediction(value=float(v), uncertainty=0.0, calibration_ref=UNCALIBRATED) for v in out
        ]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self._net.parameters())

    def save(self, path: str | Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self._net.state_dict(), Path(path) / "w.pt")

    @classmethod
    def load(cls, path: str | Path) -> FakeGraphModel:
        model = cls()
        model._net.load_state_dict(torch.load(Path(path) / "w.pt", weights_only=True))
        return model


# ------------------------------- tests --------------------------------------- #
def test_gradient_training_reduces_loss(reg_dataset: Dataset) -> None:
    model = ModelRegistry.build("fingerprint-mlp", {"input_dim": 256, "n_members": 2, "seed": 0})
    result = Trainer(TrainConfig(epochs=12, lr=5e-3, batch_size=6, seed=0)).fit(model, reg_dataset)
    assert result.history[-1].train_loss < result.history[0].train_loss
    assert result.monitor == "rmse"


def test_one_step_determinism(reg_dataset: Dataset) -> None:
    def first_loss() -> float:
        model = ModelRegistry.build(
            "fingerprint-mlp", {"input_dim": 256, "n_members": 2, "seed": 0}
        )
        res = Trainer(TrainConfig(epochs=1, lr=5e-3, batch_size=6, seed=0)).fit(model, reg_dataset)
        return res.history[0].train_loss

    assert first_loss() == first_loss()


def test_batch_backend_trains(reg_dataset: Dataset) -> None:
    model = ModelRegistry.build("random-forest-qsar", {"input_dim": 256, "n_estimators": 40})
    result = Trainer(TrainConfig(seed=0)).fit(model, reg_dataset)
    assert len(result.history) == 1
    assert result.best_metric >= 0.0


def test_backend_swap_graph_model_trains_through_same_pipeline(reg_dataset: Dataset) -> None:
    """A graph-shaped backbone trains through the UNCHANGED Trainer/featurizer seam."""
    model = FakeGraphModel(seed=0)
    result = Trainer(TrainConfig(epochs=40, lr=0.05, batch_size=6, seed=0)).fit(model, reg_dataset)
    assert result.history[-1].train_loss < result.history[0].train_loss


def test_checkpoint_resume_equivalence(reg_dataset: Dataset, tmp_path: Path) -> None:
    cfg = {"lr": 5e-3, "batch_size": 6, "seed": 0}
    full = ModelRegistry.build("fingerprint-mlp", {"input_dim": 256, "n_members": 2, "seed": 0})
    Trainer(TrainConfig(epochs=6, **cfg)).fit(full, reg_dataset)
    expected = [p.value for p in full.predict_molecules(reg_dataset.molecules)]

    half = ModelRegistry.build("fingerprint-mlp", {"input_dim": 256, "n_members": 2, "seed": 0})
    Trainer(TrainConfig(epochs=3, checkpoint_dir=str(tmp_path), **cfg)).fit(half, reg_dataset)
    resumed = ModelRegistry.build("fingerprint-mlp", {"input_dim": 256, "n_members": 2, "seed": 0})
    Trainer(TrainConfig(epochs=6, **cfg)).resume(tmp_path, resumed, reg_dataset)
    got = [p.value for p in resumed.predict_molecules(reg_dataset.molecules)]

    assert np.allclose(expected, got, atol=1e-5)


def test_batch_resume_is_rejected(reg_dataset: Dataset, tmp_path: Path) -> None:
    import pytest

    from molaris_core.errors import ComputeError

    model = ModelRegistry.build("random-forest-qsar", {"input_dim": 256})
    with pytest.raises(ComputeError):
        Trainer(TrainConfig()).fit(model, reg_dataset, resume_from=tmp_path)


def test_early_stopping_halts(reg_dataset: Dataset) -> None:
    model = ModelRegistry.build("fingerprint-mlp", {"input_dim": 256, "n_members": 1, "seed": 0})
    # lr=0 → metric never improves → early stop after `patience` epochs.
    result = Trainer(
        TrainConfig(epochs=50, lr=0.0, batch_size=6, seed=0),
        callbacks=[EarlyStopping(patience=3)],
    ).fit(model, reg_dataset)
    assert len(result.history) < 50
