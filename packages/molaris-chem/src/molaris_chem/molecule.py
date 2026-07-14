"""The immutable ``Molecule`` value object.

A ``Molecule`` only ever exists in a *standardized, validated* state — it is the
concrete embodiment of normative requirement **N-4** ("validity at the
boundary"). Construct one with :func:`molaris_chem.standardize.standardize`;
never instantiate raw SMILES into the pipeline.

The RDKit ``Mol`` is expensive to build and not hashable, so it is reconstructed
from the canonical SMILES on demand and cached per-SMILES in a module-level LRU
cache. This keeps ``Molecule`` a small, frozen, hashable value keyed by identity
(its InChIKey ``MolId``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from molaris_core.errors import ChemistryError
from molaris_core.types import SELFIES, SMILES, MolId

if TYPE_CHECKING:  # pragma: no cover
    from rdkit.Chem import Mol

__all__ = ["Molecule"]


@lru_cache(maxsize=4096)
def _mol_from_canonical(smiles: str) -> Mol:
    """Rebuild (and cache) an RDKit ``Mol`` from a *canonical* SMILES string."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:  # pragma: no cover - canonical SMILES should always parse
        raise ChemistryError(
            "Failed to rebuild molecule from canonical SMILES", context={"smiles": smiles}
        )
    return mol


@dataclass(frozen=True, slots=True)
class Molecule:
    """A standardized, validated molecule.

    Attributes:
        canonical_smiles: RDKit canonical SMILES (the string identity).
        mol_id: canonical identity (InChIKey) — used for equality/hashing/dedup.
    """

    canonical_smiles: SMILES
    mol_id: MolId

    def __post_init__(self) -> None:
        # Widen to ``object`` so the runtime coercion/guard stays reachable under
        # strict typing (callers may pass a bare ``str`` / wrong type).
        raw_smiles: object = self.canonical_smiles
        if not isinstance(raw_smiles, SMILES):
            object.__setattr__(self, "canonical_smiles", SMILES(raw_smiles))  # type: ignore[arg-type]
        raw_id: object = self.mol_id
        if not isinstance(raw_id, MolId):
            raise ChemistryError("Molecule.mol_id must be a MolId")

    @property
    def rdkit_mol(self) -> Mol:
        """The RDKit ``Mol`` for this molecule (rebuilt from canonical SMILES)."""
        return _mol_from_canonical(str(self.canonical_smiles))

    @property
    def inchikey(self) -> str:
        """The InChIKey string (same token as :attr:`mol_id`)."""
        return self.mol_id.value

    @property
    def num_atoms(self) -> int:
        """Number of (heavy) atoms."""
        return int(self.rdkit_mol.GetNumAtoms())

    def to_selfies(self) -> SELFIES:
        """Encode as a SELFIES string."""
        import selfies as sf

        try:
            encoded = sf.encoder(str(self.canonical_smiles))
        except Exception as exc:  # selfies raises its own EncoderError family
            raise ChemistryError(
                "SELFIES encoding failed", context={"smiles": str(self.canonical_smiles)}
            ) from exc
        return SELFIES(encoded)

    def murcko_scaffold(self) -> str:
        """Bemis–Murcko scaffold as a canonical SMILES string (may be empty)."""
        from rdkit.Chem.Scaffolds import MurckoScaffold

        scaffold = MurckoScaffold.GetScaffoldForMol(self.rdkit_mol)
        from rdkit import Chem

        return str(Chem.MolToSmiles(scaffold))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Molecule) and other.mol_id == self.mol_id

    def __hash__(self) -> int:
        return hash(self.mol_id)

    def __repr__(self) -> str:
        return f"Molecule(smiles={str(self.canonical_smiles)!r}, inchikey={self.inchikey!r})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize identity to a plain JSON-safe dict."""
        return {"canonical_smiles": str(self.canonical_smiles), "inchikey": self.inchikey}
