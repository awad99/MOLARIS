"""Local filesystem content-addressed artifact store."""

from __future__ import annotations

import uuid
from pathlib import Path

from molaris_core.errors import RegistryError
from molaris_core.storage.base import ArtifactStore
from molaris_core.types.provenance import Artifact, sha256_hex

__all__ = ["LocalFileStore"]


class LocalFileStore(ArtifactStore):
    """Store artifacts on the local filesystem, sharded by digest prefix.

    Layout: ``<root>/<sha[:2]>/<sha>``. Writes are atomic (temp file + rename)
    and idempotent (identical content is written once).
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, sha256: str) -> Path:
        return self.root / sha256[:2] / sha256

    def put_bytes(self, data: bytes, *, media_type: str = "application/octet-stream") -> Artifact:
        if not isinstance(data, (bytes, bytearray)):
            raise RegistryError("put_bytes expects bytes", context={"type": type(data).__name__})
        digest = sha256_hex(bytes(data))
        destination = self._path_for(digest)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            tmp = destination.parent / f".{digest}.{uuid.uuid4().hex}.tmp"
            tmp.write_bytes(bytes(data))
            tmp.replace(destination)  # atomic within the same filesystem
        return Artifact(
            sha256=digest,
            uri=self.uri_for(digest),
            size_bytes=len(data),
            media_type=media_type,
        )

    def get_bytes(self, sha256: str) -> bytes:
        path = self._path_for(sha256)
        if not path.exists():
            raise RegistryError("Artifact not found", context={"sha256": sha256})
        return path.read_bytes()

    def exists(self, sha256: str) -> bool:
        return self._path_for(sha256).exists()

    def uri_for(self, sha256: str) -> str:
        return self._path_for(sha256).resolve().as_uri()
