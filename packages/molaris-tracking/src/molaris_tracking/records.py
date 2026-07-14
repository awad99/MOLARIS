"""Serializable records for runs and registered models (N-3, N-5).

These are plain, JSON-round-trippable value objects shared by every tracking
backend, so the backend-contract test suite can assert identical behavior
regardless of where the bytes actually live.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from molaris_core.errors import RegistryError, ValidationError
from molaris_core.types import Artifact, utc_now_iso

__all__ = [
    "GateResult",
    "ModelCard",
    "RegisteredModel",
    "RunRecord",
    "RunStatus",
    "Stage",
]

RunStatus = Literal["running", "completed", "failed"]
Stage = Literal["development", "staging", "production_research"]
_STAGES: tuple[Stage, ...] = ("development", "staging", "production_research")


@dataclass(slots=True)
class RunRecord:
    """A single tracked run: params, metrics, artifacts, lineage, provenance."""

    run_id: str
    name: str
    status: RunStatus = "running"
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)  # name -> sha256
    lineage: list[str] = field(default_factory=list)  # input content hashes
    snapshot: dict[str, Any] | None = None  # RunSnapshot.to_dict()
    created_at: str = field(default_factory=utc_now_iso)
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "name": self.name,
            "status": self.status,
            "params": self.params,
            "metrics": self.metrics,
            "artifacts": self.artifacts,
            "lineage": self.lineage,
            "snapshot": self.snapshot,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunRecord:
        return cls(
            run_id=data["run_id"],
            name=data["name"],
            status=data.get("status", "running"),
            params=dict(data.get("params", {})),
            metrics=dict(data.get("metrics", {})),
            artifacts=dict(data.get("artifacts", {})),
            lineage=list(data.get("lineage", [])),
            snapshot=data.get("snapshot"),
            created_at=data.get("created_at", utc_now_iso()),
            finished_at=data.get("finished_at"),
        )


@dataclass(frozen=True, slots=True)
class ModelCard:
    """A minimal model card (N-5): what the model is, and its non-medical caveat."""

    name: str
    task: str
    description: str
    training_data_hash: str
    caveat: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "task": self.task,
            "description": self.description,
            "training_data_hash": self.training_data_hash,
            "caveat": self.caveat,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelCard:
        return cls(
            name=data["name"],
            task=data["task"],
            description=data.get("description", ""),
            training_data_hash=data.get("training_data_hash", ""),
            caveat=data["caveat"],
        )


@dataclass(slots=True)
class RegisteredModel:
    """A versioned model in the registry."""

    name: str
    version: int
    stage: Stage
    artifact: Artifact
    model_card: ModelCard
    metrics: dict[str, float] = field(default_factory=dict)
    lineage: list[str] = field(default_factory=list)
    run_id: str | None = None
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "stage": self.stage,
            "artifact": {
                "sha256": self.artifact.sha256,
                "uri": self.artifact.uri,
                "size_bytes": self.artifact.size_bytes,
                "media_type": self.artifact.media_type,
            },
            "model_card": self.model_card.to_dict(),
            "metrics": self.metrics,
            "lineage": self.lineage,
            "run_id": self.run_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegisteredModel:
        art = data["artifact"]
        return cls(
            name=data["name"],
            version=int(data["version"]),
            stage=data["stage"],
            artifact=Artifact(
                sha256=art["sha256"],
                uri=art["uri"],
                size_bytes=int(art["size_bytes"]),
                media_type=art.get("media_type", "application/octet-stream"),
            ),
            model_card=ModelCard.from_dict(data["model_card"]),
            metrics=dict(data.get("metrics", {})),
            lineage=list(data.get("lineage", [])),
            run_id=data.get("run_id"),
            created_at=data.get("created_at", utc_now_iso()),
        )


def validate_stage(stage: str) -> Stage:
    if stage not in _STAGES:
        raise ValidationError("Unknown stage", context={"stage": stage, "allowed": list(_STAGES)})
    return stage


@dataclass(frozen=True, slots=True)
class GateResult:
    """Outcome of a promotion gate check (N-5)."""

    passed: bool
    reasons: tuple[str, ...] = ()

    def require(self) -> None:
        if not self.passed:
            raise RegistryError("Promotion gate failed", context={"reasons": list(self.reasons)})
