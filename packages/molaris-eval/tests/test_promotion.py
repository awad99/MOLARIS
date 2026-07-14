"""Tests for the promotion gate (N-5) and its integration with the registry."""

from __future__ import annotations

import pytest

from molaris_core.errors import RegistryError
from molaris_core.types import Artifact
from molaris_eval import PromotionCriteria, ResearchPromotionGate, gate_metrics
from molaris_tracking import FileBackend, ModelCard, RegisteredModel, Registry


def _model(metrics: dict[str, float], *, caveat: str = "Research use only.") -> RegisteredModel:
    art = Artifact(sha256="0" * 64, uri="file://x", size_bytes=1)
    card = ModelCard(
        name="m", task="regression", description="d", training_data_hash="h", caveat=caveat
    )
    return RegisteredModel("m", 1, "staging", art, card, metrics=metrics)


def test_gate_passes_calibrated_leak_free_model() -> None:
    gate = ResearchPromotionGate()
    model = _model(gate_metrics(calibration_error=0.05, leakage_clean=True))
    assert gate(model, "production_research").passed


def test_gate_blocks_miscalibrated() -> None:
    gate = ResearchPromotionGate()
    result = gate(
        _model(gate_metrics(calibration_error=0.5, leakage_clean=True)), "production_research"
    )
    assert not result.passed
    assert any("calibration_error" in r for r in result.reasons)


def test_gate_blocks_leakage() -> None:
    gate = ResearchPromotionGate()
    result = gate(
        _model(gate_metrics(calibration_error=0.01, leakage_clean=False)), "production_research"
    )
    assert not result.passed
    assert any("leakage" in r for r in result.reasons)


def test_gate_requires_calibration_metric() -> None:
    gate = ResearchPromotionGate()
    result = gate(_model({}), "production_research")
    assert not result.passed
    assert any("calibration_error" in r for r in result.reasons)


def test_gate_requires_caveat() -> None:
    gate = ResearchPromotionGate()
    model = _model(gate_metrics(calibration_error=0.01, leakage_clean=True), caveat="  ")
    assert not gate(model, "production_research").passed


def test_gate_allows_lower_stages() -> None:
    gate = ResearchPromotionGate()
    assert gate(_model({}), "staging").passed


def test_custom_criteria_threshold() -> None:
    strict = ResearchPromotionGate(PromotionCriteria(max_calibration_error=0.01))
    model = _model(gate_metrics(calibration_error=0.05, leakage_clean=True))
    assert not strict(model, "production_research").passed


def test_gate_integrates_with_registry_promote(tmp_path: object) -> None:
    backend = FileBackend(tmp_path)  # type: ignore[arg-type]
    registry = Registry(backend, gate=ResearchPromotionGate())
    art = Artifact(sha256="0" * 64, uri="file://x", size_bytes=1)
    card = ModelCard("m", "regression", "d", "h", "Research use only.")

    good = registry.register(
        "m",
        artifact=art,
        model_card=card,
        metrics=gate_metrics(calibration_error=0.02, leakage_clean=True),
    )
    promoted = registry.promote("m", good.version, "production_research")
    assert promoted.stage == "production_research"

    bad = registry.register(
        "bad",
        artifact=art,
        model_card=card,
        metrics=gate_metrics(calibration_error=0.9, leakage_clean=True),
    )
    with pytest.raises(RegistryError):
        registry.promote("bad", bad.version, "production_research")
