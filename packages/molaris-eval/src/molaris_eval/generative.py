"""Distribution-level metrics for a set of generated molecules.

Validity/uniqueness/novelty/diversity summarize *how good a batch of candidates
is as a set* — complementing the per-molecule predictions. Similarity is Tanimoto
over ECFP fingerprints. (FCD is deferred — it needs a heavy pretrained network.)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from molaris_chem import FeatureSpec, Molecule, featurize, standardize
from molaris_chem.standardize import validate

__all__ = [
    "GenerativeMetrics",
    "generative_report",
    "internal_diversity",
    "kl_divergence_descriptors",
    "novelty",
    "scaffold_diversity",
    "uniqueness",
    "validity",
]

_ECFP = FeatureSpec(kind="ecfp", n_bits=1024, radius=2)


def validity(smiles: Sequence[str]) -> float:
    """Fraction of raw SMILES that pass the N-4 boundary."""
    if not smiles:
        return 0.0
    return float(np.mean([validate(s).is_valid for s in smiles]))


def uniqueness(molecules: Sequence[Molecule]) -> float:
    """Fraction of molecules that are distinct identities."""
    if not molecules:
        return 0.0
    return len({m.mol_id for m in molecules}) / len(molecules)


def novelty(molecules: Sequence[Molecule], reference: Sequence[Molecule]) -> float:
    """Fraction of molecules whose identity is absent from ``reference``."""
    if not molecules:
        return 0.0
    known = {m.mol_id for m in reference}
    return float(np.mean([m.mol_id not in known for m in molecules]))


def scaffold_diversity(molecules: Sequence[Molecule]) -> float:
    """Fraction of distinct Bemis–Murcko scaffolds."""
    if not molecules:
        return 0.0
    return len({m.murcko_scaffold() for m in molecules}) / len(molecules)


def _fingerprints(molecules: Sequence[Molecule]) -> np.ndarray:
    return np.stack([featurize(m, _ECFP) for m in molecules], axis=0)


def _tanimoto_matrix(fps: np.ndarray) -> np.ndarray:
    inter = fps @ fps.T
    counts = fps.sum(axis=1)
    union = counts[:, None] + counts[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, inter / union, 0.0)
    return sim


def internal_diversity(molecules: Sequence[Molecule]) -> float:
    """1 − mean pairwise Tanimoto similarity (higher ⇒ more diverse)."""
    if len(molecules) < 2:
        return 0.0
    sim = _tanimoto_matrix(_fingerprints(molecules))
    n = sim.shape[0]
    off_diagonal = (sim.sum() - np.trace(sim)) / (n * (n - 1))
    return float(1.0 - off_diagonal)


def kl_divergence_descriptors(
    generated: Sequence[Molecule], reference: Sequence[Molecule], *, n_bins: int = 20
) -> float:
    """KL(reference ‖ generated) over the molecular-weight distribution.

    A cheap distributional check that generated molecules occupy a similar
    property region to the reference set. Lower is closer.
    """
    if not generated or not reference:
        return float("inf")
    from molaris_chem import descriptors

    gen_mw = np.array([descriptors(m)["molecular_weight"] for m in generated])
    ref_mw = np.array([descriptors(m)["molecular_weight"] for m in reference])
    lo = float(min(gen_mw.min(), ref_mw.min()))
    hi = float(max(gen_mw.max(), ref_mw.max()))
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, n_bins + 1)
    p, _ = np.histogram(ref_mw, bins=edges, density=False)
    q, _ = np.histogram(gen_mw, bins=edges, density=False)
    # Laplace-smooth and normalize to avoid log(0)/division by zero.
    p_smooth = (p + 1.0) / (p.sum() + n_bins)
    q_smooth = (q + 1.0) / (q.sum() + n_bins)
    return float(np.sum(p_smooth * np.log(p_smooth / q_smooth)))


@dataclass(frozen=True, slots=True)
class GenerativeMetrics:
    validity: float
    uniqueness: float
    novelty: float
    internal_diversity: float
    scaffold_diversity: float

    def as_dict(self) -> dict[str, float]:
        return {
            "validity": self.validity,
            "uniqueness": self.uniqueness,
            "novelty": self.novelty,
            "internal_diversity": self.internal_diversity,
            "scaffold_diversity": self.scaffold_diversity,
        }


def generative_report(smiles: Sequence[str], reference: Sequence[Molecule]) -> GenerativeMetrics:
    """Compute the full generative metric panel from raw generated SMILES."""
    mols: list[Molecule] = []
    for s in smiles:
        try:
            mols.append(standardize(s))
        except Exception:  # invalid molecules are excluded from set-level metrics
            continue
    return GenerativeMetrics(
        validity=validity(smiles),
        uniqueness=uniqueness(mols),
        novelty=novelty(mols, reference),
        internal_diversity=internal_diversity(mols),
        scaffold_diversity=scaffold_diversity(mols),
    )
