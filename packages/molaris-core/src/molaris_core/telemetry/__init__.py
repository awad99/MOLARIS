"""Thin OpenTelemetry helpers.

The rest of MOLARIS should import spans/tracers from here rather than depending
on OpenTelemetry directly, so the tracing backend stays swappable and tracing is
a no-op unless explicitly configured. With no configured provider, OpenTelemetry
returns a no-op tracer, so ``span(...)`` is always safe to call.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Span, Tracer

__all__ = ["configure_telemetry", "get_tracer", "span"]

_configured = False


def configure_telemetry(*, enabled: bool = False, service_name: str = "molaris") -> None:
    """Install a real tracer provider when ``enabled``; otherwise stay no-op.

    Idempotent: only the first successful ``enabled=True`` call installs a
    provider (OpenTelemetry forbids replacing it).
    """
    global _configured
    if enabled and not _configured:
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        trace.set_tracer_provider(provider)
        _configured = True


def get_tracer(name: str = "molaris") -> Tracer:
    """Return a tracer from the active provider (no-op if none configured)."""
    return trace.get_tracer(name)


@contextmanager
def span(name: str, *, tracer: Tracer | None = None, **attributes: Any) -> Iterator[Span]:
    """Context manager wrapping a current span with optional attributes.

    Args:
        name: span name.
        tracer: tracer to use; defaults to :func:`get_tracer`. Passing an
            explicit tracer is useful in tests (isolated provider/exporter).
        **attributes: attributes to set on the span.
    """
    active_tracer = tracer if tracer is not None else get_tracer()
    with active_tracer.start_as_current_span(name) as current:
        for key, value in attributes.items():
            current.set_attribute(key, value)
        yield current
