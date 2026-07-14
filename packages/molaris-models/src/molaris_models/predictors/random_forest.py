"""RandomForestQSAR — a deliberately **non-torch** backend (sklearn).

Its purpose is architectural proof: if the ``Model`` ABC and the training
pipeline can drive a random forest that trains in one closed-form ``fit`` call
and has no gradients, then the abstraction is genuinely backend-agnostic and not
secretly torch-shaped. Uncertainty comes from the spread of per-tree predictions
(N-2).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray

from molaris_chem import FeatureSpec
from molaris_core.errors import ComputeError
from molaris_core.types import UNCALIBRATED, Prediction
from molaris_models.base import Family, Model, ModelMetadata, Task, TrainingKind
from molaris_models.featurizers import FeatureBatch, FingerprintFeaturizer
from molaris_models.featurizers.base import Batch
from molaris_models.registry import ModelRegistry

__all__ = ["RandomForestQSAR"]


class RandomForestQSAR(Model):
    """A random-forest QSAR predictor with per-tree uncertainty."""

    def __init__(
        self,
        *,
        input_dim: int,
        task: Task = Task.REGRESSION,
        n_estimators: int = 100,
        max_depth: int | None = None,
        seed: int = 0,
        feature_spec: FeatureSpec | None = None,
        name: str = "random-forest-qsar",
    ) -> None:
        if task not in (Task.REGRESSION, Task.CLASSIFICATION):
            raise ComputeError(
                "RandomForestQSAR supports regression/classification only",
                context={"task": str(task)},
            )
        self._input_dim = input_dim
        self._task = Task(task)
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._seed = seed
        self._name = name
        self._featurizer = FingerprintFeaturizer(feature_spec or FeatureSpec(n_bits=input_dim))
        self._forest: Any | None = None

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name=self._name,
            task=self._task,
            family=Family.PREDICTOR,
            training_kind=TrainingKind.BATCH,
            featurizer_key=self._featurizer.spec_key,
            extra={"n_estimators": self._n_estimators},
        )

    @property
    def featurizer(self) -> FingerprintFeaturizer:
        return self._featurizer

    def num_parameters(self) -> int:
        if self._forest is None:
            return 0
        return int(sum(est.tree_.node_count for est in self._forest.estimators_))

    # -- batch-training capability ------------------------------------------ #
    def fit(self, features: NDArray[Any], targets: NDArray[Any], *, seed: int = 0) -> None:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        x = np.ascontiguousarray(features, dtype=np.float32)
        random_state = seed or self._seed
        if self._task == Task.CLASSIFICATION:
            forest: Any = RandomForestClassifier(
                n_estimators=self._n_estimators,
                max_depth=self._max_depth,
                random_state=random_state,
                n_jobs=1,
            )
            forest.fit(x, np.asarray(targets).astype(int))
        else:
            forest = RandomForestRegressor(
                n_estimators=self._n_estimators,
                max_depth=self._max_depth,
                random_state=random_state,
                n_jobs=1,
            )
            forest.fit(x, np.asarray(targets, dtype=np.float64))
        self._forest = forest

    # -- prediction with uncertainty (N-2) ---------------------------------- #
    def _features(self, batch: Batch) -> NDArray[np.float32]:
        if not isinstance(batch, FeatureBatch):
            raise ComputeError(
                "RandomForestQSAR requires a FeatureBatch", context={"got": type(batch).__name__}
            )
        return np.ascontiguousarray(batch.features, dtype=np.float32)

    def predict_with_uncertainty(self, batch: Batch) -> list[Prediction[float]]:
        if self._forest is None:
            raise ComputeError("RandomForestQSAR must be fit before prediction")
        x = self._features(batch)
        if x.shape[0] == 0:
            return []
        # Per-tree predictions → (n_trees, N). For a classifier we vote the
        # positive-class label per tree; for a regressor we take raw outputs.
        if self._task == Task.CLASSIFICATION:
            per_tree = np.stack([est.predict(x) for est in self._forest.estimators_], axis=0)
        else:
            per_tree = np.stack([est.predict(x) for est in self._forest.estimators_], axis=0)
        mean = per_tree.mean(axis=0)
        std = per_tree.std(axis=0)
        return [
            Prediction(
                value=float(mean[i]),
                uncertainty=float(std[i]),
                calibration_ref=UNCALIBRATED,
                extra={"task": str(self._task), "n_trees": int(per_tree.shape[0])},
            )
            for i in range(mean.shape[0])
        ]

    # -- serialization ------------------------------------------------------ #
    def _config(self) -> dict[str, object]:
        return {
            "input_dim": self._input_dim,
            "task": str(self._task),
            "n_estimators": self._n_estimators,
            "max_depth": self._max_depth,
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
        if self._forest is not None:
            joblib.dump(self._forest, directory / "forest.joblib")

    @classmethod
    def load(cls, path: str | Path) -> RandomForestQSAR:
        directory = Path(path)
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        spec = cfg.pop("feature_spec")
        model = cls(
            input_dim=cfg["input_dim"],
            task=Task(cfg["task"]),
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            seed=cfg["seed"],
            feature_spec=FeatureSpec(
                kind=spec["kind"], n_bits=spec["n_bits"], radius=spec["radius"]
            ),
            name=cfg["name"],
        )
        forest_path = directory / "forest.joblib"
        if forest_path.exists():
            model._forest = joblib.load(forest_path)
        return model


@ModelRegistry.register("random-forest-qsar")
def _build_random_forest(**cfg: Any) -> RandomForestQSAR:
    task = cfg.get("task", "regression")
    return RandomForestQSAR(
        input_dim=int(cfg.get("input_dim", 2048)),
        task=task if isinstance(task, Task) else Task(task),
        n_estimators=int(cfg.get("n_estimators", 100)),
        max_depth=cfg.get("max_depth"),
        seed=int(cfg.get("seed", 0)),
    )
