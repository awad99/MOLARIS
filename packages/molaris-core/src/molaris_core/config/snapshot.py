"""Immutable, content-addressed run-configuration snapshots (reproducibility, N-3).

A :class:`RunSnapshot` freezes the exact resolved configuration + seed + code
commit that a run used. Its ``content_hash`` is deterministic across processes
and machines (canonical JSON; wall-clock time excluded), so a result "exists"
only if it can be tied back to the snapshot that produced it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from molaris_core.config.settings import Settings
from molaris_core.types.provenance import canonical_json, sha256_hex, utc_now_iso

__all__ = ["RunSnapshot"]


@dataclass(frozen=True)
class RunSnapshot:
    """A frozen snapshot of a run's configuration.

    Attributes:
        config: the resolved config as a JSON-safe, read-only mapping.
        seed: the RNG seed used.
        code_commit: git commit SHA (or ``None`` outside a repo).
        created_at: ISO-8601 UTC timestamp (metadata; excluded from identity).
    """

    config: Mapping[str, Any]
    seed: int
    code_commit: str | None = None
    created_at: str = field(default_factory=utc_now_iso, compare=False)

    def __post_init__(self) -> None:
        # Round-trip through canonical JSON to guarantee the config is JSON-safe
        # and deterministically ordered, then make it read-only.
        normalized = json.loads(canonical_json(dict(self.config)))
        object.__setattr__(self, "config", MappingProxyType(normalized))

    @property
    def content_hash(self) -> str:
        """Deterministic identity of this snapshot (config + seed + code commit)."""
        payload = {
            "config": dict(self.config),
            "seed": self.seed,
            "code_commit": self.code_commit,
        }
        return sha256_hex(canonical_json(payload).encode())

    def __hash__(self) -> int:
        return hash(self.content_hash)

    @classmethod
    def freeze(cls, settings: Settings, *, code_commit: str | None = None) -> RunSnapshot:
        """Freeze a :class:`Settings` instance into a snapshot."""
        return cls(
            config=settings.model_dump(mode="json"),
            seed=int(settings.seed),
            code_commit=code_commit,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain, JSON-safe dict including the content hash."""
        return {
            "config": dict(self.config),
            "seed": self.seed,
            "code_commit": self.code_commit,
            "created_at": self.created_at,
            "content_hash": self.content_hash,
        }
