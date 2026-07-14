"""Artifact storage: abstraction, local backend, and a URI-dispatch factory."""

from __future__ import annotations

from molaris_core.errors import ValidationError
from molaris_core.storage.base import ArtifactStore
from molaris_core.storage.local import LocalFileStore

__all__ = ["ArtifactStore", "LocalFileStore", "build_store"]

_SCHEME_SEP = "://"


def build_store(uri: str) -> ArtifactStore:
    """Construct an :class:`ArtifactStore` from a URI or path.

    - ``file://<path>`` or a bare local path (incl. Windows ``C:\\...``) →
      :class:`LocalFileStore`.
    - ``s3://...`` → planned backend (raises ``NotImplementedError``; the seam
      exists so adoption is drop-in).

    Raises:
        ValidationError: for an unsupported URI scheme.
    """
    if uri.startswith("file" + _SCHEME_SEP):
        return LocalFileStore(uri[len("file" + _SCHEME_SEP) :] or ".")
    # A bare path (no scheme separator) is local. Checking for the "://"
    # separator explicitly avoids mistaking a Windows drive letter ("C:") for a
    # URI scheme, which urllib.parse would do.
    if _SCHEME_SEP not in uri:
        return LocalFileStore(uri or ".")
    scheme = uri.split(_SCHEME_SEP, 1)[0].lower()
    if scheme == "s3":
        raise NotImplementedError(
            "S3 artifact store is a planned backend (seam); not yet available"
        )
    raise ValidationError(f"Unsupported artifact-store scheme: {scheme!r}", context={"uri": uri})
