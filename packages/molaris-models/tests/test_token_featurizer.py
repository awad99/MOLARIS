"""Tests for the SMILES token featurizer."""

from __future__ import annotations

import pytest
import torch

from molaris_chem import standardize
from molaris_models.featurizers.token import TokenBatch, TokenFeaturizer, smiles_vocab


def test_vocab_has_specials_first() -> None:
    vocab = smiles_vocab()
    assert vocab["[PAD]"] == 0
    assert vocab["[UNK]"] == 1
    assert vocab["[CLS]"] == 2
    assert vocab["[SEP]"] == 3


def test_dim_is_max_len_and_spec_key_stable() -> None:
    feat = TokenFeaturizer(max_len=64)
    assert feat.dim == 64
    assert feat.max_len == 64
    assert feat.spec_key == f"smiles-token:v{feat.vocab_size}:L64"


def test_encode_wraps_with_cls_sep() -> None:
    feat = TokenFeaturizer(max_len=32)
    ids = feat.encode("CCO")
    assert ids[0] == smiles_vocab()["[CLS]"]
    assert ids[-1] == smiles_vocab()["[SEP]"]
    assert len(ids) == 5  # CLS + C + C + O + SEP


def test_encode_truncates_to_max_len() -> None:
    feat = TokenFeaturizer(max_len=6)
    ids = feat.encode("CCCCCCCCCCCC")
    assert len(ids) == 6  # CLS + 4 body + SEP


def test_collate_pads_and_masks() -> None:
    feat = TokenFeaturizer(max_len=16)
    mols = [standardize(s) for s in ["CCO", "c1ccccc1", "CC(=O)O"]]
    batch = feat.featurize_batch(mols)
    assert isinstance(batch, TokenBatch)
    assert batch.input_ids.shape == (3, 16)
    assert batch.attention_mask.shape == (3, 16)
    assert batch.input_ids.dtype == torch.long
    # Attention mask matches the number of real (non-pad) tokens per row.
    for i, mol in enumerate(mols):
        assert int(batch.attention_mask[i].sum()) == len(feat.encode(str(mol.canonical_smiles)))


def test_unknown_token_maps_to_unk() -> None:
    feat = TokenFeaturizer(max_len=16)
    # A rare bracket atom not in the fixed vocab decodes to [UNK].
    ids = feat.encode("[Xe]")
    assert smiles_vocab()["[UNK]"] in ids


def test_max_len_floor() -> None:
    with pytest.raises(ValueError):
        TokenFeaturizer(max_len=2)
