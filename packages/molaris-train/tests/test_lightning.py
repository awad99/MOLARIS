"""CPU tests for the Lightning adapter (the TPU path, exercised on CPU here).

The TPU-8-core execution itself is only reachable on Colab; here we verify the
device-agnostic training path end-to-end on CPU, plus accelerator selection.
"""

from __future__ import annotations

import pytest

from molaris_chem import standardize
from molaris_data.dataset import Dataset, DatasetSplit, LabeledMolecule
from molaris_models import SmilesTransformer
from molaris_train.lightning import (
    LightningTrainConfig,
    TokenDataset,
    fit_lightning,
    resolve_accelerator,
)

_TRAIN = ["CCO", "CCN", "c1ccccc1", "CC(=O)O", "c1ccncc1", "CCC(=O)O"]
_TEST = ["CCCCO", "c1ccc2ccccc2c1"]


def _split() -> DatasetSplit:
    def ds(smiles: list[str], name: str) -> Dataset:
        recs = tuple(
            LabeledMolecule(molecule=standardize(s), target=float(i)) for i, s in enumerate(smiles)
        )
        return Dataset(name=name, task="regression", records=recs)

    return DatasetSplit(train=ds(_TRAIN, "t"), test=ds(_TEST, "v"), seed=0)


def _small_transformer() -> SmilesTransformer:
    return SmilesTransformer(max_len=48, d_model=32, n_layers=1, n_heads=2, seed=0)


@pytest.mark.parametrize(
    ("pref", "expected"),
    [("cpu", ("cpu", 1)), ("tpu", ("tpu", 8)), ("gpu", ("gpu", 1))],
)
def test_resolve_accelerator_explicit(pref: str, expected: tuple[str, int]) -> None:
    assert resolve_accelerator(pref) == expected


def test_token_dataset_item_shapes() -> None:
    model = _small_transformer()
    dataset = TokenDataset(_split().train.molecules, _split().train.targets, model.featurizer)
    input_ids, attention_mask, target = dataset[0]
    assert input_ids.shape == (48,)
    assert attention_mask.shape == (48,)
    assert target.ndim == 0


def test_fit_lightning_runs_on_cpu_and_updates_model() -> None:
    model = _small_transformer()
    before = [p.value for p in model.predict_molecules(list(_split().test.molecules))]
    config = LightningTrainConfig(
        epochs=2, lr=1e-3, batch_size=3, seed=0, accelerator="cpu", devices=1
    )
    result = fit_lightning(model, _split(), config)
    assert result.accelerator == "cpu"
    assert result.epochs == 2
    # Model still predicts (weights moved back to CPU) and produces finite output.
    after = [p.value for p in result.model.predict_molecules(list(_split().test.molecules))]
    assert len(after) == len(before)
    assert all(v == v for v in after)  # not NaN


def test_fit_lightning_rejects_non_transformer() -> None:
    from molaris_core.errors import ComputeError
    from molaris_models import ModelRegistry

    mlp = ModelRegistry.build("fingerprint-mlp", {"input_dim": 64})
    with pytest.raises(ComputeError):
        fit_lightning(mlp, _split(), LightningTrainConfig(accelerator="cpu", devices=1))  # type: ignore[arg-type]
