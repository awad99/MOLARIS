"""Shared fixtures for molaris-tracking tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from molaris_core.config import RunSnapshot, load_settings
from molaris_core.types import Artifact
from molaris_tracking import FileBackend, ModelCard
from molaris_tracking.backends.base import TrackingBackend


@pytest.fixture
def backend(tmp_path: Path) -> TrackingBackend:
    """A FileBackend rooted in a temp dir (the parametrization seam for backends)."""
    return FileBackend(tmp_path / "runs")


@pytest.fixture
def snapshot() -> RunSnapshot:
    return RunSnapshot.freeze(load_settings(), code_commit="deadbeef")


@pytest.fixture
def sample_artifact(backend: TrackingBackend) -> Artifact:
    return backend.store.put_bytes(b"model-weights", media_type="application/octet-stream")


@pytest.fixture
def model_card() -> ModelCard:
    return ModelCard(
        name="fingerprint-mlp",
        task="regression",
        description="reference backend",
        training_data_hash="abc123",
        caveat="Research use only. Not a medical device.",
    )
