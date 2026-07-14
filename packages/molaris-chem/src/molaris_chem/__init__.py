"""molaris-chem - the cheminformatics validity boundary (N-4).

Standardization/validation gate raw SMILES into canonical :class:`Molecule`
value objects; featurization, descriptors, scaffolds, and structural/property
filters operate only on those validated molecules.
"""

from __future__ import annotations

from rdkit import RDLogger as _RDLogger

from molaris_chem.descriptors import (
    LipinskiReport,
    descriptors,
    lipinski,
    qed,
    sa_score,
)
from molaris_chem.featurize import FeatureSpec, featurize
from molaris_chem.filters import (
    FilterResult,
    PropertyRange,
    brenk_filter,
    pains_filter,
    property_filter,
)
from molaris_chem.molecule import Molecule
from molaris_chem.standardize import ValidationReport, from_selfies, standardize, validate

# MOLARIS surfaces chemistry errors through its own typed hierarchy and
# ``ValidationReport``s, so silence RDKit's C++ stderr logger (parse-error spam
# on invalid inputs would otherwise flood batch curation and CLI output). RDKit
# is only ever *called* lazily inside functions, so doing this after the (import-
# only) submodule imports is safe.
_RDLogger.DisableLog("rdApp.*")

__version__ = "0.1.0"

__all__ = [
    "FeatureSpec",
    "FilterResult",
    "LipinskiReport",
    "Molecule",
    "PropertyRange",
    "ValidationReport",
    "__version__",
    "brenk_filter",
    "descriptors",
    "featurize",
    "from_selfies",
    "lipinski",
    "pains_filter",
    "property_filter",
    "qed",
    "sa_score",
    "standardize",
    "validate",
]
