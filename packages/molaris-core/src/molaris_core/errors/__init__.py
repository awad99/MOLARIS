"""Typed exception hierarchy for MOLARIS.

Every error raised by MOLARIS code should be a :class:`MolarisError` (or a
subclass), so callers can catch the whole family with one ``except`` and so
errors carry structured, machine-readable ``context`` instead of ad-hoc strings.

The hierarchy is intentionally small and stable; it is depended on by every
other package.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "ChemistryError",
    "ComputeError",
    "MolarisError",
    "RegistryError",
    "SafetyPolicyError",
    "ValidationError",
]


class MolarisError(Exception):
    """Base class for all MOLARIS errors.

    Args:
        message: human-readable description. Falls back to the subclass's
            :attr:`default_message` when omitted.
        context: optional structured detail (field names, values, ids). Kept as
            a plain ``dict`` so it serializes cleanly into logs.
    """

    default_message: str = "A MOLARIS error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.message: str = message if message is not None else self.default_message
        self.context: dict[str, Any] = dict(context) if context else {}
        super().__init__(self.message)

    def __str__(self) -> str:
        if self.context:
            rendered = ", ".join(f"{k}={v!r}" for k, v in sorted(self.context.items()))
            return f"{self.message} ({rendered})"
        return self.message

    def __repr__(self) -> str:
        return f"{type(self).__name__}(message={self.message!r}, context={self.context!r})"


class ValidationError(MolarisError):
    """Input or configuration failed validation."""

    default_message = "Input failed validation."


class ChemistryError(MolarisError):
    """A cheminformatics operation failed (parsing, standardization, ...)."""

    default_message = "A cheminformatics operation failed."


class ComputeError(MolarisError):
    """A compute/job execution error (training, generation, docking, ...)."""

    default_message = "A compute execution error occurred."


class RegistryError(MolarisError):
    """An artifact store / model registry error (missing artifact, promotion)."""

    default_message = "A registry or artifact-store error occurred."


class SafetyPolicyError(MolarisError):
    """An operation was blocked by a responsible-use / safety policy (§19.7)."""

    default_message = "Operation blocked by a responsible-use / safety policy."
