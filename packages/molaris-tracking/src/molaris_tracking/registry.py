"""The model registry with a stage lifecycle and an injectable promotion gate.

``register`` assigns the next version; ``promote`` moves a version along
``development → staging → production_research``. Promotion to
``production_research`` (N-5) must pass a :class:`PromotionGate` — but the gate
*logic* lives in ``molaris-eval``, not here. The registry only knows the gate as
a callable it is handed, so ``tracking`` never depends on ``eval`` (keeping the
package DAG acyclic). The gate is injected per-``promote`` call or at
construction.
"""

from __future__ import annotations

from typing import Protocol

from molaris_core.errors import RegistryError
from molaris_core.types import Artifact
from molaris_tracking.backends.base import TrackingBackend
from molaris_tracking.records import (
    GateResult,
    ModelCard,
    RegisteredModel,
    Stage,
    validate_stage,
)

__all__ = ["PromotionGate", "Registry"]


class PromotionGate(Protocol):
    """A predicate deciding whether a model may be promoted (N-5)."""

    def __call__(self, model: RegisteredModel, target_stage: Stage) -> GateResult: ...


class Registry:
    """A versioned model registry over a :class:`TrackingBackend`."""

    def __init__(self, backend: TrackingBackend, *, gate: PromotionGate | None = None) -> None:
        self._backend = backend
        self._gate = gate

    def register(
        self,
        name: str,
        *,
        artifact: Artifact,
        model_card: ModelCard,
        metrics: dict[str, float] | None = None,
        lineage: list[str] | None = None,
        run_id: str | None = None,
    ) -> RegisteredModel:
        """Register a new version of ``name`` (auto-incrementing the version)."""
        existing = self._backend.models_named(name)
        version = (existing[-1].version + 1) if existing else 1
        model = RegisteredModel(
            name=name,
            version=version,
            stage="development",
            artifact=artifact,
            model_card=model_card,
            metrics=dict(metrics or {}),
            lineage=list(lineage or []),
            run_id=run_id,
        )
        self._backend.save_model(model)
        return model

    def get(self, name: str, version: int | None = None) -> RegisteredModel:
        """Get a specific version, or the latest when ``version`` is ``None``."""
        versions = self._backend.models_named(name)
        if not versions:
            raise RegistryError("Model not found", context={"name": name})
        if version is None:
            return versions[-1]
        for model in versions:
            if model.version == version:
                return model
        raise RegistryError("Model version not found", context={"name": name, "version": version})

    def list(self, name: str | None = None) -> list[RegisteredModel]:
        """List all versions of ``name``, or every registered model."""
        return self._backend.models_named(name) if name else self._backend.list_models()

    def get_stage(self, name: str, stage: Stage) -> RegisteredModel | None:
        """The highest version of ``name`` currently at ``stage`` (or ``None``)."""
        matches = [m for m in self._backend.models_named(name) if m.stage == stage]
        return matches[-1] if matches else None

    def promote(
        self,
        name: str,
        version: int,
        target_stage: Stage,
        *,
        gate: PromotionGate | None = None,
    ) -> RegisteredModel:
        """Move a version to ``target_stage``, enforcing the gate for research use.

        Raises:
            RegistryError: if the target stage is unknown, or promotion to
                ``production_research`` fails (or lacks) the promotion gate.
        """
        target_stage = validate_stage(target_stage)
        model = self.get(name, version)

        if target_stage == "production_research":
            active_gate = gate or self._gate
            if active_gate is None:
                raise RegistryError(
                    "Promotion to production_research requires a promotion gate",
                    context={"name": name, "version": version},
                )
            result = active_gate(model, target_stage)
            result.require()

        model.stage = target_stage
        self._backend.save_model(model)
        return model
