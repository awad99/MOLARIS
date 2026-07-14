"""Tests for provenance / artifact value objects and hashing helpers."""

from __future__ import annotations

import pytest

from molaris_core.errors import ValidationError
from molaris_core.types.provenance import (
    Artifact,
    Provenance,
    canonical_json,
    sha256_hex,
    utc_now_iso,
)

_VALID_SHA = "a" * 64


def test_canonical_json_is_order_independent() -> None:
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert canonical_json({"a": 1}) == '{"a":1}'


def test_sha256_hex() -> None:
    assert sha256_hex(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_utc_now_iso_has_timezone() -> None:
    assert utc_now_iso().endswith("+00:00")


class TestArtifact:
    def test_valid(self) -> None:
        art = Artifact(sha256=_VALID_SHA, uri="file:///x", size_bytes=10)
        assert art.content_hash == _VALID_SHA
        assert art.media_type == "application/octet-stream"

    @pytest.mark.parametrize("bad", ["", "xyz", "A" * 64, "a" * 63])
    def test_bad_sha_rejected(self, bad: str) -> None:
        with pytest.raises(ValidationError):
            Artifact(sha256=bad, uri="file:///x", size_bytes=1)

    def test_empty_uri_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Artifact(sha256=_VALID_SHA, uri="  ", size_bytes=1)

    def test_negative_size_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Artifact(sha256=_VALID_SHA, uri="file:///x", size_bytes=-1)

    def test_bool_size_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Artifact(sha256=_VALID_SHA, uri="file:///x", size_bytes=True)  # type: ignore[arg-type]

    def test_created_at_excluded_from_equality(self) -> None:
        a = Artifact(sha256=_VALID_SHA, uri="file:///x", size_bytes=1, created_at="t1")
        b = Artifact(sha256=_VALID_SHA, uri="file:///x", size_bytes=1, created_at="t2")
        assert a == b


class TestProvenance:
    def test_valid_and_hash_stable(self) -> None:
        p = Provenance(code_commit="abc", config_hash="cfg", seed=0, inputs=["h1", "h2"])
        assert p.inputs == ("h1", "h2")
        assert p.content_hash == p.content_hash

    def test_hash_excludes_time_and_tool_versions(self) -> None:
        a = Provenance(
            code_commit="abc",
            config_hash="cfg",
            seed=1,
            inputs=["h"],
            tool_versions={"rdkit": "2024.1"},
            created_at="t1",
        )
        b = Provenance(
            code_commit="abc",
            config_hash="cfg",
            seed=1,
            inputs=["h"],
            tool_versions={"rdkit": "9999.9"},
            created_at="t2",
        )
        assert a.content_hash == b.content_hash

    def test_hash_is_input_order_independent(self) -> None:
        a = Provenance(code_commit=None, config_hash="cfg", seed=1, inputs=["a", "b"])
        b = Provenance(code_commit=None, config_hash="cfg", seed=1, inputs=["b", "a"])
        assert a.content_hash == b.content_hash

    def test_seed_change_changes_hash(self) -> None:
        a = Provenance(code_commit=None, config_hash="cfg", seed=1)
        b = Provenance(code_commit=None, config_hash="cfg", seed=2)
        assert a.content_hash != b.content_hash

    def test_inputs_string_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Provenance(code_commit=None, config_hash="cfg", seed=1, inputs="oops")  # type: ignore[arg-type]

    def test_bad_config_hash_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Provenance(code_commit=None, config_hash="", seed=1)

    def test_bad_seed_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Provenance(code_commit=None, config_hash="cfg", seed=True)  # type: ignore[arg-type]

    def test_tool_versions_immutable(self) -> None:
        p = Provenance(code_commit=None, config_hash="cfg", seed=1, tool_versions={"a": "1"})
        with pytest.raises(TypeError):
            p.tool_versions["a"] = "2"  # type: ignore[index]
