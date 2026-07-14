"""Tests for structured logging and correlation-ID propagation."""

from __future__ import annotations

import json

import pytest

from molaris_core.logging import (
    _add_correlation_id,
    bind_correlation_id,
    clear_correlation_id,
    configure_logging,
    get_correlation_id,
    get_logger,
)


@pytest.fixture(autouse=True)
def _reset_correlation_id() -> object:
    clear_correlation_id()
    yield
    clear_correlation_id()


def test_bind_and_get_correlation_id() -> None:
    assert get_correlation_id() is None
    bind_correlation_id("req-123")
    assert get_correlation_id() == "req-123"
    clear_correlation_id()
    assert get_correlation_id() is None


def test_add_correlation_id_processor_injects_when_bound() -> None:
    bind_correlation_id("abc")
    event = _add_correlation_id(None, "info", {})
    assert event["correlation_id"] == "abc"


def test_add_correlation_id_processor_noop_when_unbound() -> None:
    assert _add_correlation_id(None, "info", {}) == {}


def test_add_correlation_id_does_not_overwrite_existing() -> None:
    bind_correlation_id("abc")
    event = _add_correlation_id(None, "info", {"correlation_id": "explicit"})
    assert event["correlation_id"] == "explicit"


def test_json_output_contains_structured_fields(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    bind_correlation_id("corr-1")
    get_logger("test").info("hello", answer=42)
    line = capsys.readouterr().out.strip().splitlines()[-1]
    record = json.loads(line)
    assert record["event"] == "hello"
    assert record["answer"] == 42
    assert record["level"] == "info"
    assert record["correlation_id"] == "corr-1"
    assert "timestamp" in record


def test_console_renderer_emits_output(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=False)
    get_logger("test").info("plain message")
    assert "plain message" in capsys.readouterr().out


def test_level_filtering_suppresses_below_threshold(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="WARNING", json=True)
    log = get_logger("test")
    log.info("suppressed")
    log.warning("kept")
    out = capsys.readouterr().out
    assert "suppressed" not in out
    assert "kept" in out


def test_unknown_level_falls_back_to_info(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="NOPE", json=True)
    get_logger("test").info("still logged")
    assert "still logged" in capsys.readouterr().out
