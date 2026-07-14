"""Featurization: turn a :class:`Molecule` into a fixed numeric vector.

The concrete featurizers here (ECFP/Morgan bits, MACCS keys, RDKit 2D
descriptors) all reduce to a deterministic ``float32`` ``numpy`` vector so the
model layer can consume them without knowing which representation was chosen.
Non-fingerprint representations (graphs, tokens, 3D) live behind the
``Featurizer`` seam in ``molaris-models`` and are intentionally *not* implemented
here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from molaris_chem.descriptors import descriptors as descriptor_panel
from molaris_chem.molecule import Molecule
from molaris_core.errors import ChemistryError

__all__ = ["FeatureSpec", "featurize"]

FeatureKind = Literal["ecfp", "maccs", "descriptors"]


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Declarative featurization spec (part of a model's identity/lineage).

    Attributes:
        kind: which representation to compute.
        n_bits: fingerprint length (``ecfp`` only).
        radius: Morgan radius (``ecfp`` only).
    """

    kind: FeatureKind = "ecfp"
    n_bits: int = 2048
    radius: int = 2

    def __post_init__(self) -> None:
        if self.kind not in ("ecfp", "maccs", "descriptors"):
            raise ChemistryError("Unknown feature kind", context={"kind": self.kind})
        if self.n_bits <= 0:
            raise ChemistryError("n_bits must be positive", context={"n_bits": self.n_bits})
        if self.radius < 0:
            raise ChemistryError("radius must be >= 0", context={"radius": self.radius})

    @property
    def dim(self) -> int:
        """The output vector length for this spec."""
        if self.kind == "ecfp":
            return self.n_bits
        if self.kind == "maccs":
            return 167  # RDKit MACCS keys are 1-indexed up to 166 (+ bit 0)
        return len(_DESCRIPTOR_KEYS)

    def key(self) -> str:
        """A stable string identity for lineage/caching."""
        return f"{self.kind}:n{self.n_bits}:r{self.radius}"


# Fixed, ordered descriptor keys so the descriptor vector is stable across runs.
_DESCRIPTOR_KEYS: tuple[str, ...] = (
    "molecular_weight",
    "logp",
    "tpsa",
    "num_h_donors",
    "num_h_acceptors",
    "num_rotatable_bonds",
    "num_aromatic_rings",
    "num_rings",
    "fraction_csp3",
    "num_heavy_atoms",
)


def _ecfp(mol: Molecule, spec: FeatureSpec) -> NDArray[np.float32]:
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=spec.radius, fpSize=spec.n_bits)
    fp = gen.GetFingerprint(mol.rdkit_mol)
    arr = np.zeros((spec.n_bits,), dtype=np.float32)
    from rdkit.DataStructs import ConvertToNumpyArray

    ConvertToNumpyArray(fp, arr)
    return arr.astype(np.float32)


def _maccs(mol: Molecule) -> NDArray[np.float32]:
    from rdkit.Chem import MACCSkeys

    fp = MACCSkeys.GenMACCSKeys(mol.rdkit_mol)
    arr = np.zeros((167,), dtype=np.float32)
    from rdkit.DataStructs import ConvertToNumpyArray

    ConvertToNumpyArray(fp, arr)
    return arr.astype(np.float32)


def _descriptors(mol: Molecule) -> NDArray[np.float32]:
    panel = descriptor_panel(mol)
    return np.array([panel[k] for k in _DESCRIPTOR_KEYS], dtype=np.float32)


def featurize(mol: Molecule, spec: FeatureSpec | None = None) -> NDArray[np.float32]:
    """Featurize ``mol`` into a deterministic ``float32`` vector per ``spec``."""
    spec = spec or FeatureSpec()
    if spec.kind == "ecfp":
        return _ecfp(mol, spec)
    if spec.kind == "maccs":
        return _maccs(mol)
    return _descriptors(mol)
