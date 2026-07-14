"""SMILES token featurizer — the tokenized-input representation seam.

Tokenizes canonical SMILES with the standard SMILES regex against a fixed,
code-defined vocabulary (so it serializes with the model config, no fitted
tokenizer state to persist) and collates into **fixed-length** ``input_ids`` /
``attention_mask`` tensors. Fixed padding is deliberate: static shapes avoid XLA
recompilation on TPU. This is the representation the ``SmilesTransformer`` backend
consumes; the fingerprint and future graph/3D seams are unaffected.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import cast

import torch

from molaris_chem import Molecule
from molaris_models.featurizers.base import Batch, Featurizer

__all__ = ["TokenBatch", "TokenFeaturizer", "smiles_vocab"]

# Standard SMILES tokenization regex (Schwaller et al.): bracket atoms are one
# token; two-letter organics (Cl, Br) stay intact; everything else is a symbol.
_SMILES_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)

_SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]

# A fixed, curated SMILES token set covering common organic chemistry. Anything
# outside it maps to ``[UNK]`` — sufficient for the walking skeleton; a fitted
# vocabulary is a later refinement.
_TOKENS = [
    # organic subset (upper = aliphatic, lower = aromatic)
    "C",
    "N",
    "O",
    "S",
    "P",
    "F",
    "I",
    "B",
    "Cl",
    "Br",
    "c",
    "n",
    "o",
    "s",
    "p",
    # bonds / branch / structure
    "(",
    ")",
    "=",
    "#",
    "-",
    "+",
    "\\",
    "/",
    ":",
    "~",
    "@",
    ".",
    "*",
    # ring-closure digits
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "%10",
    "%11",
    "%12",
    # common bracket atoms / charges / stereo
    "[nH]",
    "[NH]",
    "[N+]",
    "[N-]",
    "[NH+]",
    "[NH2+]",
    "[NH3+]",
    "[nH+]",
    "[n+]",
    "[n-]",
    "[O-]",
    "[O+]",
    "[o+]",
    "[OH+]",
    "[S+]",
    "[S-]",
    "[s+]",
    "[SH]",
    "[C@]",
    "[C@@]",
    "[C@H]",
    "[C@@H]",
    "[CH]",
    "[CH2]",
    "[cH]",
    "[C-]",
    "[CH-]",
    "[P+]",
    "[PH]",
    "[B-]",
    "[Si]",
    "[Se]",
    "[se]",
    "[As]",
    "[Na+]",
    "[K+]",
    "[Cl-]",
    "[H]",
    "[2H]",
    "[13C]",
]


def smiles_vocab() -> dict[str, int]:
    """The fixed token→id vocabulary (specials first)."""
    tokens = _SPECIAL + _TOKENS
    return {token: i for i, token in enumerate(tokens)}


_VOCAB = smiles_vocab()
_PAD_ID = _VOCAB["[PAD]"]
_UNK_ID = _VOCAB["[UNK]"]
_CLS_ID = _VOCAB["[CLS]"]
_SEP_ID = _VOCAB["[SEP]"]


def _tokenize(smiles: str) -> list[str]:
    return _SMILES_REGEX.findall(smiles)


@dataclass(frozen=True, slots=True)
class TokenBatch(Batch):
    """Padded token ids + attention mask, both ``(N, max_len)`` long tensors."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor

    @property
    def size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])


class TokenFeaturizer(Featurizer):
    """Tokenize SMILES into fixed-length id sequences for a transformer."""

    def __init__(self, max_len: int = 128) -> None:
        if max_len < 3:
            raise ValueError("max_len must leave room for [CLS]/[SEP] (>= 3)")
        self._max_len = max_len
        self._vocab = _VOCAB

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def max_len(self) -> int:
        return self._max_len

    @property
    def pad_id(self) -> int:
        return _PAD_ID

    @property
    def spec_key(self) -> str:
        return f"smiles-token:v{self.vocab_size}:L{self._max_len}"

    @property
    def dim(self) -> int:
        return self._max_len

    def encode(self, smiles: str) -> list[int]:
        """Encode a SMILES string to ``[CLS] … [SEP]`` ids (truncated to max_len)."""
        body = [self._vocab.get(tok, _UNK_ID) for tok in _tokenize(smiles)]
        body = body[: self._max_len - 2]
        return [_CLS_ID, *body, _SEP_ID]

    def featurize(self, molecule: Molecule) -> list[int]:
        return self.encode(str(molecule.canonical_smiles))

    def collate(self, representations: Sequence[object]) -> TokenBatch:
        sequences = [list(cast("Iterable[int]", r)) for r in representations]
        n = len(sequences)
        input_ids = torch.full((n, self._max_len), _PAD_ID, dtype=torch.long)
        attention_mask = torch.zeros((n, self._max_len), dtype=torch.long)
        for i, seq in enumerate(sequences):
            length = min(len(seq), self._max_len)
            input_ids[i, :length] = torch.tensor(seq[:length], dtype=torch.long)
            attention_mask[i, :length] = 1
        return TokenBatch(input_ids=input_ids, attention_mask=attention_mask)
