"""Compute-device resolution.

Kept dependency-light on purpose: ``molaris-core`` must not hard-depend on
torch. CUDA availability is probed via a lazy import, and the probe is injectable
so device selection is fully testable without a GPU (or without torch installed).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from molaris_core.errors import ValidationError

__all__ = ["Device", "resolve_device"]

Device = Literal["cpu", "cuda"]


def _torch_cuda_available() -> bool:
    """Best-effort probe for CUDA via an optional torch import."""
    try:
        import torch
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(
    preference: str = "auto",
    *,
    cuda_available: Callable[[], bool] | None = None,
) -> Device:
    """Resolve a concrete device from a preference.

    Args:
        preference: ``"auto"`` (cuda if available else cpu), ``"cpu"``, or
            ``"cuda"`` (raises if unavailable).
        cuda_available: optional override for the CUDA probe (testing).

    Raises:
        ValidationError: for ``"cuda"`` when unavailable, or an unknown value.
    """
    probe = cuda_available if cuda_available is not None else _torch_cuda_available
    normalized = (preference or "auto").lower()

    if normalized == "cpu":
        return "cpu"
    if normalized == "cuda":
        if not probe():
            raise ValidationError("CUDA requested but not available")
        return "cuda"
    if normalized == "auto":
        return "cuda" if probe() else "cpu"
    raise ValidationError(
        f"Unknown device preference: {preference!r}", context={"preference": preference}
    )
