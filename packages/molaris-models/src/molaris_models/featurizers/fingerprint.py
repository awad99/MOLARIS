"""The concrete fingerprint featurizer + its dense feature batch."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from molaris_chem import FeatureSpec, Molecule, featurize
from molaris_models.featurizers.base import Batch, Featurizer

__all__ = ["FeatureBatch", "FingerprintFeaturizer"]


@dataclass(frozen=True, slots=True)
class FeatureBatch(Batch):
    """A dense ``(N, D)`` feature matrix (representation for fingerprint models)."""

    features: NDArray[np.float32]

    @property
    def size(self) -> int:
        return int(self.features.shape[0])

    @property
    def dim(self) -> int:
        return int(self.features.shape[1])


class FingerprintFeaturizer(Featurizer):
    """Featurize molecules into fixed-length fingerprint / descriptor vectors."""

    def __init__(self, spec: FeatureSpec | None = None) -> None:
        self._spec = spec or FeatureSpec()

    @property
    def spec(self) -> FeatureSpec:
        return self._spec

    @property
    def spec_key(self) -> str:
        return self._spec.key()

    @property
    def dim(self) -> int:
        return self._spec.dim

    def featurize(self, molecule: Molecule) -> NDArray[np.float32]:
        return featurize(molecule, self._spec)

    def collate(self, representations: Sequence[object]) -> FeatureBatch:
        arrays = [np.asarray(r, dtype=np.float32) for r in representations]
        if not arrays:
            return FeatureBatch(features=np.zeros((0, self._spec.dim), dtype=np.float32))
        return FeatureBatch(features=np.stack(arrays, axis=0))
