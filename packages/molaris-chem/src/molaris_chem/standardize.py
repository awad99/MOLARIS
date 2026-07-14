"""Standardization and validation — the N-4 boundary.

``standardize`` turns a raw SMILES into a canonical :class:`Molecule` (largest
fragment, neutralized charges, canonical tautomer, canonical SMILES, InChIKey
identity) or raises :class:`ChemistryError`. ``validate`` is the non-raising
counterpart: it returns a :class:`ValidationReport` so callers can triage a batch
without exception control-flow.

The standardization pipeline is deterministic: the same input SMILES always
yields the same canonical output, which is what makes ``std(std(x)) == std(x)``
(the idempotency property test) hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

from molaris_chem.molecule import Molecule
from molaris_core.errors import ChemistryError
from molaris_core.types import SMILES, MolId

if TYPE_CHECKING:  # pragma: no cover
    from rdkit.Chem import Mol
    from rdkit.Chem.MolStandardize import rdMolStandardize

__all__ = ["ValidationReport", "from_selfies", "standardize", "validate"]


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Outcome of validating a raw SMILES (non-raising).

    Attributes:
        input_smiles: the raw input.
        is_valid: whether a standardized molecule could be produced.
        canonical_smiles: canonical SMILES when valid, else ``None``.
        errors: human-readable reasons the input was rejected.
        warnings: non-fatal notes (e.g. multi-fragment salt was stripped).
    """

    input_smiles: str
    is_valid: bool
    canonical_smiles: str | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)


@lru_cache(maxsize=1)
def _standardizer() -> tuple[
    rdMolStandardize.LargestFragmentChooser,
    rdMolStandardize.Uncharger,
    rdMolStandardize.TautomerEnumerator,
]:
    """Build (once) the RDKit standardization components."""
    from rdkit.Chem.MolStandardize import rdMolStandardize

    return (
        rdMolStandardize.LargestFragmentChooser(),
        rdMolStandardize.Uncharger(),
        rdMolStandardize.TautomerEnumerator(),
    )


def _standardize_mol(mol: Mol) -> Mol:
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    largest, uncharger, tautomers = _standardizer()
    mol = rdMolStandardize.Cleanup(mol)
    mol = largest.choose(mol)
    mol = uncharger.uncharge(mol)
    mol = tautomers.Canonicalize(mol)
    Chem.SanitizeMol(mol)
    return mol


def standardize(smiles: str) -> Molecule:
    """Standardize a raw SMILES into a canonical :class:`Molecule`.

    Raises:
        ChemistryError: if ``smiles`` is empty, unparseable, or fails
            sanitization / standardization.
    """
    from rdkit import Chem

    from molaris_core.errors import ValidationError

    try:
        raw = SMILES(smiles)  # syntactic guard (non-empty str)
    except ValidationError as exc:
        # Present a uniform chemistry-boundary error to callers.
        raise ChemistryError(exc.message, context=exc.context) from exc
    mol = Chem.MolFromSmiles(str(raw))
    if mol is None:
        raise ChemistryError("Unparseable SMILES", context={"smiles": str(raw)})

    try:
        mol = _standardize_mol(mol)
    except ChemistryError:
        raise
    except Exception as exc:
        raise ChemistryError("Standardization failed", context={"smiles": str(raw)}) from exc

    canonical = Chem.MolToSmiles(mol)
    if not canonical:
        raise ChemistryError(
            "Standardization produced an empty molecule", context={"smiles": str(raw)}
        )
    inchikey = Chem.MolToInchiKey(mol)
    if not inchikey:
        raise ChemistryError("Failed to compute InChIKey", context={"smiles": canonical})

    return Molecule(canonical_smiles=SMILES(canonical), mol_id=MolId(inchikey))


def from_selfies(selfies: str) -> Molecule:
    """Decode a SELFIES string and standardize it into a :class:`Molecule`.

    SELFIES is constructed to be *syntactically* robust, but the decoded SMILES
    still passes through the same N-4 boundary as any other input.
    """
    import selfies as sf

    try:
        smiles = sf.decoder(str(selfies))
    except Exception as exc:
        raise ChemistryError("SELFIES decoding failed", context={"selfies": selfies}) from exc
    if not smiles:
        raise ChemistryError("SELFIES decoded to empty SMILES", context={"selfies": selfies})
    return standardize(smiles)


def validate(smiles: str) -> ValidationReport:
    """Validate a raw SMILES without raising; returns a :class:`ValidationReport`."""
    warnings: list[str] = []
    if "." in (smiles or ""):
        warnings.append("multi-fragment input; largest fragment retained")
    try:
        mol = standardize(smiles)
    except ChemistryError as exc:
        return ValidationReport(
            input_smiles=smiles, is_valid=False, errors=(exc.message,), warnings=tuple(warnings)
        )
    return ValidationReport(
        input_smiles=smiles,
        is_valid=True,
        canonical_smiles=str(mol.canonical_smiles),
        warnings=tuple(warnings),
    )
