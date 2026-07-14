"""Tests for reproducible run-configuration snapshots."""

from __future__ import annotations

import pytest

from molaris_core.config.settings import load_settings
from molaris_core.config.snapshot import RunSnapshot


def test_freeze_from_settings() -> None:
    settings = load_settings(overrides={"seed": 7})
    snap = RunSnapshot.freeze(settings, code_commit="deadbeef")
    assert snap.seed == 7
    assert snap.code_commit == "deadbeef"
    assert snap.config["seed"] == 7


def test_content_hash_is_deterministic() -> None:
    settings = load_settings(overrides={"seed": 7})
    a = RunSnapshot.freeze(settings, code_commit="c1")
    b = RunSnapshot.freeze(settings, code_commit="c1")
    assert a.content_hash == b.content_hash


def test_created_at_excluded_from_identity() -> None:
    settings = load_settings(overrides={"seed": 1})
    a = RunSnapshot(config=settings.model_dump(mode="json"), seed=1, created_at="t1")
    b = RunSnapshot(config=settings.model_dump(mode="json"), seed=1, created_at="t2")
    assert a.content_hash == b.content_hash
    assert a == b


def test_seed_change_changes_hash() -> None:
    a = RunSnapshot.freeze(load_settings(overrides={"seed": 1}))
    b = RunSnapshot.freeze(load_settings(overrides={"seed": 2}))
    assert a.content_hash != b.content_hash


def test_config_is_read_only() -> None:
    snap = RunSnapshot.freeze(load_settings())
    with pytest.raises(TypeError):
        snap.config["seed"] = 99  # type: ignore[index]


def test_config_is_json_safe() -> None:
    # data_dir is a Path; freezing must serialize it to a JSON-safe value.
    snap = RunSnapshot.freeze(load_settings())
    assert isinstance(snap.config["data_dir"], str)


def test_hashable_by_content() -> None:
    snap = RunSnapshot.freeze(load_settings(overrides={"seed": 3}))
    assert hash(snap) == hash(snap.content_hash)
    assert snap in {snap}


def test_to_dict_includes_hash() -> None:
    snap = RunSnapshot.freeze(load_settings(), code_commit="x")
    d = snap.to_dict()
    assert d["content_hash"] == snap.content_hash
    assert d["code_commit"] == "x"
    assert "created_at" in d
