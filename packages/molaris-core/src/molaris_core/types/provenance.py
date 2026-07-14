"""Provenance and artifact value objects (reproducibility / lineage, N-3).

``Artifact`` is a content-addressed reference; ``Provenance`` records what
produced a result. Both expose a deterministic ``content_hash`` that is stable
across processes and machines (canonical JSON, wall-clock time excluded), so
lineage edges can be compared and deduplicated.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any

from molaris_core.errors import ValidationError

__all__ = ["Artifact", "Provenance", "canonical_json", "sha256_hex", "utc_now_iso"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON encoding: sorted keys, no whitespace, ``str`` fallback."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_hex(data: bytes) -> str:
    """Hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class Artifact:
    """A content-addressed artifact reference.

    Attributes:
        sha256: 64-char lowercase hex digest of the content (the identity).
        uri: where the bytes live (e.g. a ``file://`` or ``s3://`` URL).
        size_bytes: content length in bytes.
        media_type: MIME type.
        created_at: ISO-8601 UTC timestamp (metadata; excluded from equality).
    """

    sha256: str
    uri: str
    size_bytes: int
    media_type: str = "application/octet-stream"
    created_at: str = field(default_factory=utc_now_iso, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise ValidationError(
                "Artifact.sha256 must be 64 lowercase hex chars", context={"sha256": self.sha256}
            )
        if not isinstance(self.uri, str) or not self.uri.strip():
            raise ValidationError("Artifact.uri must be a non-empty string")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValidationError("Artifact.size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValidationError(
                "Artifact.size_bytes must be >= 0", context={"size_bytes": self.size_bytes}
            )

    @property
    def content_hash(self) -> str:
        return self.sha256


@dataclass(frozen=True, slots=True)
class Provenance:
    """Immutable lineage record: what produced an artifact or result.

    ``content_hash`` covers only the reproducibility-relevant fields
    (code commit, config hash, seed, sorted input hashes) — not wall-clock time
    or tool versions — so two runs that *should* be identical hash identically.

    Attributes:
        code_commit: git commit SHA (or ``None`` outside a repo).
        config_hash: content hash of the frozen run config.
        seed: RNG seed used.
        inputs: content hashes of the inputs consumed.
        tool_versions: optional {tool: version} map (metadata; not in hash).
        created_at: ISO-8601 UTC timestamp (metadata; not in hash).
    """

    code_commit: str | None
    config_hash: str
    seed: int
    inputs: tuple[str, ...] = ()
    tool_versions: Mapping[str, str] = field(default_factory=dict, compare=False)
    created_at: str = field(default_factory=utc_now_iso, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config_hash, str) or not self.config_hash.strip():
            raise ValidationError("Provenance.config_hash must be a non-empty string")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValidationError("Provenance.seed must be an int")
        # ``inputs`` is annotated as a tuple, but guard at runtime against a bare
        # string/non-iterable being passed (widened to ``object`` so the check
        # is reachable under strict typing).
        raw_inputs: object = self.inputs
        if isinstance(raw_inputs, (str, bytes)) or not isinstance(raw_inputs, Iterable):
            raise ValidationError("Provenance.inputs must be an iterable of hashes")
        object.__setattr__(self, "inputs", tuple(raw_inputs))
        object.__setattr__(self, "tool_versions", MappingProxyType(dict(self.tool_versions)))

    @property
    def content_hash(self) -> str:
        payload = {
            "code_commit": self.code_commit,
            "config_hash": self.config_hash,
            "seed": self.seed,
            "inputs": sorted(self.inputs),
        }
        return sha256_hex(canonical_json(payload).encode())
