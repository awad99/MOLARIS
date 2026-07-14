"""Tests for the Run context manager and lineage capture."""

from __future__ import annotations

import pytest

from molaris_core.config import RunSnapshot
from molaris_tracking import start_run
from molaris_tracking.backends.base import TrackingBackend


def test_start_run_is_running(backend: TrackingBackend, snapshot: RunSnapshot) -> None:
    run = start_run(backend, name="train", snapshot=snapshot)
    assert backend.load_run(run.run_id).status == "running"
    assert backend.load_run(run.run_id).snapshot is not None


def test_context_manager_marks_completed(backend: TrackingBackend) -> None:
    with start_run(backend, name="train") as run:
        run.log_params({"lr": 0.01})
        run.log_metric("rmse", 0.42)
        run_id = run.run_id
    finished = backend.load_run(run_id)
    assert finished.status == "completed"
    assert finished.finished_at is not None
    assert finished.params == {"lr": 0.01}
    assert finished.metrics == {"rmse": 0.42}


def test_exception_marks_failed_and_propagates(backend: TrackingBackend) -> None:
    with pytest.raises(RuntimeError):  # noqa: SIM117
        with start_run(backend, name="train") as run:
            run_id = run.run_id
            raise RuntimeError("boom")
    assert backend.load_run(run_id).status == "failed"


def test_log_bytes_and_lineage(backend: TrackingBackend) -> None:
    with start_run(backend, name="train") as run:
        artifact = run.log_bytes(b"weights", name="model.pt")
        run.set_lineage(["dataset-hash-1"])
        run_id = run.run_id
    record = backend.load_run(run_id)
    assert record.artifacts["model.pt"] == artifact.sha256
    assert record.lineage == ["dataset-hash-1"]
    assert backend.store.get_bytes(artifact.sha256) == b"weights"


def test_log_metrics_bulk(backend: TrackingBackend) -> None:
    with start_run(backend, name="train") as run:
        run.log_metrics({"a": 1.0, "b": 2.0})
        run_id = run.run_id
    assert backend.load_run(run_id).metrics == {"a": 1.0, "b": 2.0}
