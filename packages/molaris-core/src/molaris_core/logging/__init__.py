"""Structured logging built on ``structlog``.

One place configures logging for the whole platform so every log line is
structured, timestamped, and carries a correlation ID when one is bound. The
correlation ID lives in a :class:`~contextvars.ContextVar`, so it propagates
across ``await`` boundaries and threads without being threaded through call
signatures.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import Any

import structlog
from structlog.typing import EventDict, WrappedLogger

__all__ = [
    "bind_correlation_id",
    "clear_correlation_id",
    "configure_logging",
    "get_correlation_id",
    "get_logger",
]

_correlation_id: ContextVar[str | None] = ContextVar("molaris_correlation_id", default=None)


def bind_correlation_id(value: str) -> None:
    """Bind a correlation ID for the current context (request/job/task)."""
    _correlation_id.set(value)


def get_correlation_id() -> str | None:
    """Return the correlation ID bound in the current context, if any."""
    return _correlation_id.get()


def clear_correlation_id() -> None:
    """Clear any correlation ID bound in the current context."""
    _correlation_id.set(None)


def _add_correlation_id(
    _logger: WrappedLogger, _method_name: str, event_dict: EventDict
) -> EventDict:
    """structlog processor that injects the bound correlation ID."""
    cid = _correlation_id.get()
    if cid is not None:
        event_dict.setdefault("correlation_id", cid)
    return event_dict


def configure_logging(*, level: str = "INFO", json: bool = False) -> None:
    """Configure structlog process-wide.

    Args:
        level: minimum level name (``DEBUG`` ... ``CRITICAL``).
        json: emit JSON lines (production) instead of a console renderer (dev).
    """
    numeric_level = logging.getLevelName(level.upper())
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    renderer: Any = (
        structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            _add_correlation_id,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None, **initial_values: Any) -> Any:
    """Return a bound structlog logger, optionally with initial bound fields."""
    return structlog.get_logger(name, **initial_values)
