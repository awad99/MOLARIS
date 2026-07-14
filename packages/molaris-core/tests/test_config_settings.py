"""Tests for layered settings resolution."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError as PydanticValidationError

from molaris_core.config.settings import Environment, Settings, load_settings
from molaris_core.errors import ValidationError


def test_defaults() -> None:
    s = load_settings()
    assert s.environment is Environment.DEV
    assert s.device == "auto"
    assert s.seed == 0
    assert s.tracking_backend == "file"


def test_file_layer(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("seed: 5\nlog_level: DEBUG\n", encoding="utf-8")
    s = load_settings(config_file=cfg)
    assert s.seed == 5
    assert s.log_level == "DEBUG"


def test_env_overrides_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("seed: 5\n", encoding="utf-8")
    monkeypatch.setenv("MOLARIS_SEED", "9")
    assert load_settings(config_file=cfg).seed == 9


def test_overrides_beat_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOLARIS_SEED", "9")
    assert load_settings(overrides={"seed": 11}).seed == 11


def test_missing_file_raises() -> None:
    with pytest.raises(ValidationError):
        load_settings(config_file="does-not-exist.yaml")


def test_non_mapping_file_raises(tmp_path: Path) -> None:
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_settings(config_file=cfg)


def test_empty_file_is_ok(tmp_path: Path) -> None:
    cfg = tmp_path / "empty.yaml"
    cfg.write_text("", encoding="utf-8")
    assert load_settings(config_file=cfg).seed == 0


def test_invalid_value_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOLARIS_TRACKING_BACKEND", "not-a-backend")
    with pytest.raises(ValidationError):
        load_settings()


def test_settings_is_frozen() -> None:
    s = load_settings()
    with pytest.raises(PydanticValidationError):
        s.seed = 3  # type: ignore[misc]
    assert s.seed == 0


def test_env_coercion_types(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOLARIS_LOG_JSON", "true")
    monkeypatch.setenv("MOLARIS_ENVIRONMENT", "prod")
    s = load_settings()
    assert s.log_json is True
    assert s.environment is Environment.PROD


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=60)
@given(
    file_val=st.none() | st.integers(0, 2**32 - 1),
    env_val=st.none() | st.integers(0, 2**32 - 1),
    override_val=st.none() | st.integers(0, 2**32 - 1),
)
def test_precedence_property(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_val: int | None,
    env_val: int | None,
    override_val: int | None,
) -> None:
    monkeypatch.delenv("MOLARIS_SEED", raising=False)
    config_file: Path | None = None
    if file_val is not None:
        config_file = tmp_path / "c.yaml"
        config_file.write_text(f"seed: {file_val}\n", encoding="utf-8")
    if env_val is not None:
        monkeypatch.setenv("MOLARIS_SEED", str(env_val))
    overrides = {"seed": override_val} if override_val is not None else None

    resolved = load_settings(config_file=config_file, overrides=overrides).seed

    if override_val is not None:
        expected = override_val
    elif env_val is not None:
        expected = env_val
    elif file_val is not None:
        expected = file_val
    else:
        expected = 0
    assert resolved == expected


def test_settings_directly_constructible() -> None:
    # Smoke: the model can be built directly (defaults path).
    assert Settings().seed == 0
