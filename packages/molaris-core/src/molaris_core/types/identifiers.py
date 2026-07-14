"""Domain identifier value objects.

These are deliberately lightweight. In particular, ``SMILES``/``SELFIES`` here
are *syntactic* wrappers only — chemical validity (parseable structure, sane
valences, canonicalization) is enforced at the cheminformatics boundary in
``molaris-chem``, never in ``molaris-core`` (which has no RDKit dependency).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from molaris_core.errors import ValidationError

__all__ = ["SELFIES", "SMILES", "MolId", "Seed"]

_INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
_MAX_SEED = 2**32


class SMILES(str):
    """A SMILES string (syntactic wrapper).

    Guarantees only a non-empty, stripped ``str``. Chemical validity is the
    responsibility of ``molaris-chem``. Being a ``str`` subclass, it is directly
    usable anywhere a string is expected while making intent explicit in type
    signatures.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> SMILES:
        if not isinstance(value, str):
            raise ValidationError("SMILES must be a string", context={"type": type(value).__name__})
        stripped = value.strip()
        if not stripped:
            raise ValidationError("SMILES must not be empty")
        return super().__new__(cls, stripped)


class SELFIES(str):
    """A SELFIES string (syntactic wrapper).

    Guarantees a non-empty, stripped ``str`` whose tokens look bracketed
    (``[...]``). Full grammar validation belongs to ``molaris-chem``.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> SELFIES:
        if not isinstance(value, str):
            raise ValidationError(
                "SELFIES must be a string", context={"type": type(value).__name__}
            )
        stripped = value.strip()
        if not stripped:
            raise ValidationError("SELFIES must not be empty")
        if not (stripped.startswith("[") and stripped.endswith("]")):
            raise ValidationError(
                "SELFIES must be composed of bracketed tokens", context={"value": stripped}
            )
        return super().__new__(cls, stripped)


@dataclass(frozen=True, slots=True)
class MolId:
    """Canonical molecule identity.

    Typically an InChIKey computed at the chem boundary; ``molaris-core`` only
    requires a non-empty token. Use :meth:`from_inchikey` to additionally
    enforce the InChIKey format.
    """

    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or not self.value.strip():
            raise ValidationError("MolId must be a non-empty string")

    @classmethod
    def from_inchikey(cls, inchikey: str) -> MolId:
        if not isinstance(inchikey, str) or not _INCHIKEY_RE.match(inchikey):
            raise ValidationError("Invalid InChIKey format", context={"value": inchikey})
        return cls(inchikey)

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class Seed:
    """A reproducibility seed in ``[0, 2**32)``.

    :meth:`derive` produces child seeds deterministically from a label, so a
    single top-level seed can seed many sub-processes reproducibly and stably
    across platforms.
    """

    value: int

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise ValidationError(
                "Seed must be an int", context={"type": type(self.value).__name__}
            )
        if not (0 <= self.value < _MAX_SEED):
            raise ValidationError("Seed must be in [0, 2**32)", context={"value": self.value})

    def derive(self, label: str) -> Seed:
        """Deterministically derive a child seed from ``label``."""
        if not isinstance(label, str) or not label:
            raise ValidationError("derive() label must be a non-empty string")
        digest = hashlib.sha256(f"{self.value}:{label}".encode()).digest()
        return Seed(int.from_bytes(digest[:4], "big"))

    def __int__(self) -> int:
        return self.value
