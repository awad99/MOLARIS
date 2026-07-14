"""The tracking backend contract.

A backend persists run records and registered-model records and exposes a
content-addressed :class:`ArtifactStore` for their bytes. Everything ergonomic
(the ``Run`` context manager, the ``Registry``) is built *on top* of this small
contract, so a new backend (MLflow, Postgres) only implements these primitives
and inherits the whole surface — and the shared backend-contract test suite.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from molaris_core.storage import ArtifactStore
from molaris_tracking.records import RegisteredModel, RunRecord

__all__ = ["TrackingBackend"]


class TrackingBackend(ABC):
    """Persistence primitives for runs and the model registry."""

    @property
    @abstractmethod
    def store(self) -> ArtifactStore:
        """The content-addressed artifact store backing this backend."""

    # -- runs --------------------------------------------------------------- #
    @abstractmethod
    def save_run(self, record: RunRecord) -> None:
        """Create or overwrite a run record (keyed by ``run_id``)."""

    @abstractmethod
    def load_run(self, run_id: str) -> RunRecord:
        """Load a run record (raises ``RegistryError`` if absent)."""

    @abstractmethod
    def list_runs(self) -> list[RunRecord]:
        """All run records, newest first."""

    # -- registry ----------------------------------------------------------- #
    @abstractmethod
    def save_model(self, model: RegisteredModel) -> None:
        """Persist a registered-model version."""

    @abstractmethod
    def models_named(self, name: str) -> list[RegisteredModel]:
        """All versions of ``name``, ascending by version (empty if unknown)."""

    @abstractmethod
    def list_models(self) -> list[RegisteredModel]:
        """Every registered-model version across all names."""
