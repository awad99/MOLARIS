"""Artifact-store abstraction.

A content-addressed store: bytes are keyed by their SHA-256, so identical
content is stored once and every reference is verifiable. ``LocalFileStore`` is
the local implementation; ``build_store`` dispatches on URI scheme, leaving an
``s3://`` seam for later without changing any caller.
"""

from __future__ import annotations

import mimetypes
from abc import ABC, abstractmethod
from pathlib import Path

from molaris_core.types.provenance import Artifact

__all__ = ["ArtifactStore"]


class ArtifactStore(ABC):
    """Abstract content-addressed artifact store."""

    @abstractmethod
    def put_bytes(self, data: bytes, *, media_type: str = "application/octet-stream") -> Artifact:
        """Store ``data`` and return its :class:`Artifact` reference."""

    @abstractmethod
    def get_bytes(self, sha256: str) -> bytes:
        """Return the bytes for ``sha256`` (raises ``RegistryError`` if absent)."""

    @abstractmethod
    def exists(self, sha256: str) -> bool:
        """Whether content with digest ``sha256`` is present."""

    @abstractmethod
    def uri_for(self, sha256: str) -> str:
        """Return the URI at which ``sha256`` is (or would be) stored."""

    def put_file(self, path: str | Path, *, media_type: str | None = None) -> Artifact:
        """Store a file's contents, guessing the media type from its suffix."""
        file_path = Path(path)
        resolved_type = media_type or mimetypes.guess_type(file_path.name)[0]
        return self.put_bytes(
            file_path.read_bytes(),
            media_type=resolved_type or "application/octet-stream",
        )
