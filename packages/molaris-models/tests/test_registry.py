"""Tests for the config-driven model registry."""

from __future__ import annotations

import pytest

from molaris_core.errors import RegistryError
from molaris_models import Model, ModelRegistry


@pytest.fixture(autouse=True)
def _restore_registry() -> object:
    """Snapshot and restore the process-wide registry around each test."""
    saved = dict(ModelRegistry._builders)
    yield
    ModelRegistry._builders.clear()
    ModelRegistry._builders.update(saved)


def test_reference_backends_available() -> None:
    assert {"fingerprint-mlp", "random-forest-qsar"}.issubset(set(ModelRegistry.available()))


def test_build_by_name_and_config() -> None:
    model = ModelRegistry.build("fingerprint-mlp", {"input_dim": 64, "n_members": 2})
    assert isinstance(model, Model)
    assert model.metadata.name == "fingerprint-mlp"


def test_is_registered() -> None:
    assert ModelRegistry.is_registered("random-forest-qsar")
    assert not ModelRegistry.is_registered("nonexistent-model")


def test_unknown_model_raises() -> None:
    with pytest.raises(RegistryError):
        ModelRegistry.build("ghost-net")


def test_duplicate_registration_raises() -> None:
    with pytest.raises(RegistryError):

        @ModelRegistry.register("fingerprint-mlp")
        def _dupe(**cfg: object) -> Model:  # pragma: no cover - registration fails first
            raise AssertionError


def test_builder_must_return_model() -> None:
    @ModelRegistry.register("not-a-model")
    def _bad(**cfg: object) -> Model:
        return "nope"  # type: ignore[return-value]

    with pytest.raises(RegistryError):
        ModelRegistry.build("not-a-model")
