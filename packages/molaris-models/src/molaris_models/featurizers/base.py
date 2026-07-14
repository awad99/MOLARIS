"""The featurizer seam — the real obstacle to backend pluggability.

A fingerprint vector, a molecular graph, tokenized SMILES, and a 3D conformer are
*incompatible inputs*. The :class:`Featurizer` decouples input representation from
the training/inference pipeline: every featurizer turns a :class:`Molecule` into a
representation and collates a list of representations into a :class:`Batch`. The
trainer builds its loader from ``model.featurizer`` alone, so a brand-new
representation flows through the *same* orchestration without touching it.

Only the fingerprint representation is implemented now; ``GraphFeaturizer`` (GNN),
``GraphPosEncFeaturizer`` (Graph Transformer), ``TokenFeaturizer`` (MolFormer),
and ``Conformer3DFeaturizer`` (diffusion/3D) are named seams.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from molaris_chem import Molecule

__all__ = ["Batch", "Featurizer"]


class Batch(ABC):
    """A collated minibatch of featurized molecules (representation-specific)."""

    @property
    @abstractmethod
    def size(self) -> int:
        """Number of molecules in the batch."""


class Featurizer(ABC):
    """Turns molecules into a model-consumable representation and collates them.

    Realizes the *featurizer protocol*: ``featurize`` + ``collate`` + a stable
    ``spec_key`` (for lineage/caching). Concrete implementation: fingerprints.
    """

    @property
    @abstractmethod
    def spec_key(self) -> str:
        """A stable string identity for this featurizer's configuration."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Representation dimensionality (feature length for fingerprints)."""

    @abstractmethod
    def featurize(self, molecule: Molecule) -> object:
        """Featurize one molecule into its representation."""

    @abstractmethod
    def collate(self, representations: Sequence[object]) -> Batch:
        """Collate per-molecule representations into a minibatch."""

    def featurize_batch(self, molecules: Sequence[Molecule]) -> Batch:
        """Featurize + collate a list of molecules (the common path)."""
        return self.collate([self.featurize(m) for m in molecules])
