"""The ``CandidateMolecule`` — a generated hypothesis, never a claim.

Every candidate carries the predictor's uncertainty (N-2) and a mandatory
non-medical-claims caveat (N-1/N-7). Neither can be omitted: a candidate with a
bare score and no uncertainty, or without a caveat, cannot be constructed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from molaris_chem import Molecule
from molaris_core.errors import SafetyPolicyError, ValidationError
from molaris_core.types import Prediction

__all__ = ["CAVEAT", "CandidateMolecule"]

#: The mandatory responsible-use caveat attached to every candidate (§19.7).
CAVEAT = (
    "MOLARIS candidate: an AI-generated research hypothesis only. NOT a medical "
    "device, diagnosis, or treatment recommendation. Every prediction carries "
    "uncertainty and requires independent experimental validation."
)


@dataclass(frozen=True, slots=True)
class CandidateMolecule:
    """A ranked, uncertainty-tagged candidate with a responsible-use caveat."""

    molecule: Molecule
    score: float
    prediction: Prediction[float]
    score_breakdown: dict[str, float] = field(default_factory=dict)
    caveat: str = CAVEAT

    def __post_init__(self) -> None:
        if not isinstance(self.prediction, Prediction):
            raise ValidationError("CandidateMolecule requires a Prediction (N-2)")
        if not isinstance(self.caveat, str) or not self.caveat.strip():
            raise SafetyPolicyError("CandidateMolecule must carry a non-empty caveat (N-7)")

    @property
    def smiles(self) -> str:
        return str(self.molecule.canonical_smiles)

    @property
    def uncertainty(self) -> float:
        return self.prediction.uncertainty

    def to_dict(self) -> dict[str, Any]:
        return {
            "smiles": self.smiles,
            "inchikey": self.molecule.inchikey,
            "score": self.score,
            "predicted_value": self.prediction.value,
            "uncertainty": self.prediction.uncertainty,
            "calibration_ref": self.prediction.calibration_ref,
            "score_breakdown": dict(self.score_breakdown),
            "scaffold": self.molecule.murcko_scaffold(),
            "caveat": self.caveat,
        }
