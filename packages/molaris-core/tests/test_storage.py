"""Tests for the content-addressed artifact store."""

from __future__ import annotations

from pathlib import Path

import pytest

from molaris_core.errors import RegistryError, ValidationError
from molaris_core.storage import LocalFileStore, build_store
from molaris_core.types.provenance import sha256_hex


def test_put_get_roundtrip(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path)
    art = store.put_bytes(b"hello world", media_type="text/plain")
    assert art.sha256 == sha256_hex(b"hello world")
    assert art.size_bytes == 11
    assert art.media_type == "text/plain"
    assert store.get_bytes(art.sha256) == b"hello world"
    assert store.exists(art.sha256)


def test_content_addressing_deduplicates(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path)
    a = store.put_bytes(b"same")
    b = store.put_bytes(b"same")
    assert a.sha256 == b.sha256
    assert a.uri == b.uri


def test_get_missing_raises(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path)
    with pytest.raises(RegistryError):
        store.get_bytes("0" * 64)


def test_exists_false_for_absent(tmp_path: Path) -> None:
    assert LocalFileStore(tmp_path).exists("0" * 64) is False


def test_put_non_bytes_rejected(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path)
    with pytest.raises(RegistryError):
        store.put_bytes("not bytes")  # type: ignore[arg-type]


def test_put_file(tmp_path: Path) -> None:
    src = tmp_path / "note.txt"
    src.write_bytes(b"file content")
    store = LocalFileStore(tmp_path / "store")
    art = store.put_file(src)
    assert store.get_bytes(art.sha256) == b"file content"
    assert art.media_type == "text/plain"


def test_uri_for_is_file_url(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path)
    assert store.uri_for("a" * 64).startswith("file://")


def test_sharded_layout(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path)
    art = store.put_bytes(b"payload")
    expected = tmp_path / art.sha256[:2] / art.sha256
    assert expected.exists()


class TestBuildStore:
    def test_file_uri(self, tmp_path: Path) -> None:
        store = build_store(f"file://{tmp_path}")
        assert isinstance(store, LocalFileStore)

    def test_bare_path(self, tmp_path: Path) -> None:
        assert isinstance(build_store(str(tmp_path)), LocalFileStore)

    def test_s3_is_seam(self) -> None:
        with pytest.raises(NotImplementedError):
            build_store("s3://bucket/key")

    def test_unsupported_scheme(self) -> None:
        with pytest.raises(ValidationError):
            build_store("ftp://host/path")
