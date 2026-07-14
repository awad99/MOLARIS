"""Backend-contract suite: any TrackingBackend must satisfy these behaviors.

Parametrized over the backend fixture so a future MLflow/Postgres backend is
verified by re-pointing one fixture — no bespoke test scaffolding.
"""

from __future__ import annotations

from molaris_core.types import Artifact
from molaris_tracking.backends.base import TrackingBackend
from molaris_tracking.records import ModelCard, RegisteredModel, RunRecord


def test_run_round_trip(backend: TrackingBackend) -> None:
    record = RunRecord(run_id="r1", name="train", params={"seed": 0}, metrics={"rmse": 0.5})
    backend.save_run(record)
    loaded = backend.load_run("r1")
    assert loaded.name == "train"
    assert loaded.params == {"seed": 0}
    assert loaded.metrics == {"rmse": 0.5}


def test_list_runs_newest_first(backend: TrackingBackend) -> None:
    backend.save_run(RunRecord(run_id="a", name="a", created_at="2020-01-01T00:00:00+00:00"))
    backend.save_run(RunRecord(run_id="b", name="b", created_at="2021-01-01T00:00:00+00:00"))
    assert [r.run_id for r in backend.list_runs()] == ["b", "a"]


def test_missing_run_raises(backend: TrackingBackend) -> None:
    import pytest

    from molaris_core.errors import RegistryError

    with pytest.raises(RegistryError):
        backend.load_run("nope")


def test_artifact_store_round_trip(backend: TrackingBackend) -> None:
    art = backend.store.put_bytes(b"hello")
    assert backend.store.get_bytes(art.sha256) == b"hello"


def test_model_versions_round_trip(
    backend: TrackingBackend, sample_artifact: Artifact, model_card: ModelCard
) -> None:
    m1 = RegisteredModel("m", 1, "development", sample_artifact, model_card)
    m2 = RegisteredModel("m", 2, "staging", sample_artifact, model_card)
    backend.save_model(m1)
    backend.save_model(m2)
    named = backend.models_named("m")
    assert [m.version for m in named] == [1, 2]
    assert named[1].stage == "staging"


def test_list_models_across_names(
    backend: TrackingBackend, sample_artifact: Artifact, model_card: ModelCard
) -> None:
    backend.save_model(RegisteredModel("a", 1, "development", sample_artifact, model_card))
    backend.save_model(RegisteredModel("b", 1, "development", sample_artifact, model_card))
    assert {m.name for m in backend.list_models()} == {"a", "b"}


def test_unknown_model_is_empty(backend: TrackingBackend) -> None:
    assert backend.models_named("ghost") == []
