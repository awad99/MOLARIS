# molaris-chem

The cheminformatics boundary for MOLARIS. Nothing becomes a `Molecule` until it
passes `standardize`/`validate` (normative requirement **N-4**): invalid SMILES
never propagate into the rest of the platform.

Provides the immutable `Molecule` value object, standardization (desalt,
neutralize, canonical tautomer, canonical SMILES), featurization (ECFP/Morgan,
MACCS, RDKit 2D descriptors), scaffold extraction, and structural/property
filters (Lipinski, PAINS, Brenk).
