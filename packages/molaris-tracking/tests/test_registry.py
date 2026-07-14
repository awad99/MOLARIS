"""Tests for the model registry, versioning, and the promotion gate (N-5)."""

from __future__ import annotations

import pytest

from molaris_core.errors import RegistryError
from molaris_core.types import Artifact
from molaris_tracking import GateResult, ModelCard, Registry
from molaris_tracking.backends.base import TrackingBackend
from molaris_tracking.records import RegisteredModel, Stage


def _register(reg: Registry, art: Artifact, card: ModelCard, name: str = "m") -> RegisteredModel:
    return reg.register(name, artifact=art, model_card=card, metrics={"rmse": 0.3})


def test_register_auto_increments_version(
    backend: TrackingBackend, sample_artifact: Artifact, model_card: ModelCard
) -> None:
    reg = Registry(backend)
    first = _register(reg, sample_artifact, model_card)
    second = _register(reg, sample_artifact, model_card)
    assert (first.version, second.version) == (1, 2)
    assert first.stage == "development"


def test_get_latest_and_specific(
    backend: TrackingBackend, sample_artifact: Artifact, model_card: ModelCard
) -> None:
    reg = Registry(backend)
    _register(reg, sample_artifact, model_card)
    _register(reg, sample_artifact, model_card)
    assert reg.get("m").version == 2
    assert reg.get("m", version=1).version == 1


def test_get_missing_raises(backend: TrackingBackend) -> None:
    with pytest.raises(RegistryError):
        Registry(backend).get("ghost")
    reg = Registry(backend)
    with pytest.raises(RegistryError):
        reg.get("ghost", version=5)


def test_promote_without_gate_to_staging(
    backend: TrackingBackend, sample_artifact: Artifact, model_card: ModelCard
) -> None:
    reg = Registry(backend)
    model = _register(reg, sample_artifact, model_card)
    promoted = reg.promote("m", model.version, "staging")
    assert promoted.stage == "staging"
    assert reg.get_stage("m", "staging") is not None


def test_production_requires_gate(
    backend: TrackingBackend, sample_artifact: Artifact, model_card: ModelCard
) -> None:
    reg = Registry(backend)
    model = _register(reg, sample_artifact, model_card)
    with pytest.raises(RegistryError):
        reg.promote("m", model.version, "production_research")


def test_production_gate_pass_and_fail(
    backend: TrackingBackend, sample_artifact: Artifact, model_card: ModelCard
) -> None:
    reg = Registry(backend)
    model = _register(reg, sample_artifact, model_card)

    def passing(_m: RegisteredModel, _s: Stage) -> GateResult:
        return GateResult(passed=True)

    def failing(_m: RegisteredModel, _s: Stage) -> GateResult:
        return GateResult(passed=False, reasons=("miscalibrated",))

    with pytest.raises(RegistryError):
        reg.promote("m", model.version, "production_research", gate=failing)

    promoted = reg.promote("m", model.version, "production_research", gate=passing)
    assert promoted.stage == "production_research"


def test_constructor_gate_is_used(
    backend: TrackingBackend, sample_artifact: Artifact, model_card: ModelCard
) -> None:
    def passing(_m: RegisteredModel, _s: Stage) -> GateResult:
        return GateResult(passed=True)

    reg = Registry(backend, gate=passing)
    model = _register(reg, sample_artifact, model_card)
    assert reg.promote("m", model.version, "production_research").stage == "production_research"


def test_unknown_stage_raises(
    backend: TrackingBackend, sample_artifact: Artifact, model_card: ModelCard
) -> None:
    from molaris_core.errors import ValidationError

    reg = Registry(backend)
    model = _register(reg, sample_artifact, model_card)
    with pytest.raises(ValidationError):
        reg.promote("m", model.version, "prod")  # type: ignore[arg-type]


def test_gate_result_require() -> None:
    GateResult(passed=True).require()
    with pytest.raises(RegistryError):
        GateResult(passed=False, reasons=("x",)).require()
