"""Molecular descriptors and drug-likeness scores.

QED comes straight from RDKit. Synthetic accessibility (``sa_score``) prefers
RDKit's contributed ``sascorer`` when its data file is importable, and otherwise
falls back to a small, transparent complexity proxy so the platform never hard-
fails on a missing optional data file. Both paths return a value on the familiar
1 (easy) – 10 (hard) SA scale.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from molaris_chem.molecule import Molecule

if TYPE_CHECKING:  # pragma: no cover
    from rdkit.Chem import Mol

__all__ = ["LipinskiReport", "descriptors", "lipinski", "qed", "sa_score"]


def qed(mol: Molecule) -> float:
    """Quantitative Estimate of Drug-likeness in ``[0, 1]`` (higher is better)."""
    from rdkit.Chem import QED

    return float(QED.qed(mol.rdkit_mol))


@lru_cache(maxsize=1)
def _load_sascorer() -> Callable[[Mol], float] | None:
    """Return RDKit's ``sascorer.calculateScore`` if importable, else ``None``."""
    import sys
    from pathlib import Path

    try:
        from rdkit.Chem import RDConfig

        contrib = str(Path(RDConfig.RDContribDir) / "SA_Score")
        if contrib not in sys.path:
            sys.path.append(contrib)
        import sascorer

        scorer: Callable[[Mol], float] = sascorer.calculateScore
        return scorer
    except Exception:  # pragma: no cover - depends on RDKit build layout
        return None


def _sa_proxy(mol: Mol) -> float:
    """A self-contained SA proxy on the 1–10 scale (fallback only).

    Penalizes size, ring complexity, and stereochemistry — the dominant drivers
    of synthetic difficulty — then clamps to ``[1, 10]``.
    """
    from rdkit.Chem import Descriptors, rdMolDescriptors

    n_atoms = mol.GetNumAtoms()
    n_rings = rdMolDescriptors.CalcNumRings(mol)
    n_stereo = rdMolDescriptors.CalcNumAtomStereoCenters(mol)
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    penalty = (
        0.10 * n_atoms
        + 0.50 * n_rings
        + 0.80 * n_stereo
        + 1.00 * n_spiro
        + 0.02 * Descriptors.MolWt(mol)
    )
    return float(min(10.0, max(1.0, 1.0 + math.log1p(penalty) * 2.0)))


def sa_score(mol: Molecule, *, scorer: Callable[[Mol], float] | None = None) -> float:
    """Synthetic accessibility on the 1 (easy) – 10 (hard) scale.

    Args:
        mol: the molecule to score.
        scorer: optional injected scorer (testing); by default uses RDKit's
            ``sascorer`` when available, otherwise :func:`_sa_proxy`.
    """
    fn = scorer if scorer is not None else _load_sascorer()
    if fn is None:
        return _sa_proxy(mol.rdkit_mol)
    return float(fn(mol.rdkit_mol))


@dataclass(frozen=True, slots=True)
class LipinskiReport:
    """Lipinski Rule-of-Five report."""

    molecular_weight: float
    logp: float
    h_bond_donors: int
    h_bond_acceptors: int
    violations: int

    @property
    def passes(self) -> bool:
        """True when at most one rule is violated (the usual RO5 threshold)."""
        return self.violations <= 1


def lipinski(mol: Molecule) -> LipinskiReport:
    """Compute a Lipinski Rule-of-Five report."""
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    mw = float(Descriptors.MolWt(mol.rdkit_mol))
    logp = float(Crippen.MolLogP(mol.rdkit_mol))
    donors = int(Lipinski.NumHDonors(mol.rdkit_mol))
    acceptors = int(Lipinski.NumHAcceptors(mol.rdkit_mol))
    violations = sum((mw > 500.0, logp > 5.0, donors > 5, acceptors > 10))
    return LipinskiReport(mw, logp, donors, acceptors, violations)


def descriptors(mol: Molecule) -> dict[str, float]:
    """A compact panel of RDKit 2D descriptors (deterministic ordering)."""
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

    m = mol.rdkit_mol
    return {
        "molecular_weight": float(Descriptors.MolWt(m)),
        "logp": float(Crippen.MolLogP(m)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(m)),
        "num_h_donors": float(rdMolDescriptors.CalcNumHBD(m)),
        "num_h_acceptors": float(rdMolDescriptors.CalcNumHBA(m)),
        "num_rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(m)),
        "num_aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(m)),
        "num_rings": float(rdMolDescriptors.CalcNumRings(m)),
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(m)),
        "num_heavy_atoms": float(m.GetNumHeavyAtoms()),
    }
