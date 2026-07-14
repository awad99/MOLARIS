"""Tests for the OpenTelemetry helpers."""

from __future__ import annotations

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from molaris_core import telemetry
from molaris_core.telemetry import configure_telemetry, get_tracer, span


def test_span_records_name_and_attributes() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")

    with span("do_work", tracer=tracer, molecules=3, stage="featurize"):
        pass

    finished = exporter.get_finished_spans()
    assert len(finished) == 1
    assert finished[0].name == "do_work"
    assert finished[0].attributes is not None
    assert finished[0].attributes["molecules"] == 3
    assert finished[0].attributes["stage"] == "featurize"


def test_span_with_default_tracer_is_safe() -> None:
    # No exporter/provider required: must never raise.
    with span("noop") as current:
        assert current is not None


def test_get_tracer_returns_tracer() -> None:
    assert get_tracer("x") is not None


def test_configure_telemetry_disabled_is_noop() -> None:
    before = telemetry._configured
    configure_telemetry(enabled=False)
    assert telemetry._configured == before


def test_configure_telemetry_enabled_is_idempotent() -> None:
    configure_telemetry(enabled=True, service_name="molaris-test")
    assert telemetry._configured is True
    # Second call must not raise or attempt to replace the provider.
    configure_telemetry(enabled=True)
    assert telemetry._configured is True
