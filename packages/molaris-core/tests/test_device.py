"""Tests for device resolution."""

from __future__ import annotations

import sys
import types

import pytest

from molaris_core.device import _torch_cuda_available, resolve_device
from molaris_core.errors import ValidationError


def _fake_torch(*, is_available: object) -> types.ModuleType:
    module = types.ModuleType("torch")
    module.cuda = types.SimpleNamespace(is_available=is_available)  # type: ignore[attr-defined]
    return module


def test_cpu_preference() -> None:
    assert resolve_device("cpu", cuda_available=lambda: True) == "cpu"


def test_cuda_available() -> None:
    assert resolve_device("cuda", cuda_available=lambda: True) == "cuda"


def test_cuda_unavailable_raises() -> None:
    with pytest.raises(ValidationError):
        resolve_device("cuda", cuda_available=lambda: False)


def test_auto_prefers_cuda_when_available() -> None:
    assert resolve_device("auto", cuda_available=lambda: True) == "cuda"


def test_auto_falls_back_to_cpu() -> None:
    assert resolve_device("auto", cuda_available=lambda: False) == "cpu"


def test_case_insensitive() -> None:
    assert resolve_device("CPU", cuda_available=lambda: True) == "cpu"


def test_unknown_preference_raises() -> None:
    with pytest.raises(ValidationError):
        resolve_device("tpu")


def test_default_probe_without_torch() -> None:
    # torch is not installed in the core env, so the real probe yields cpu.
    assert resolve_device("auto") == "cpu"


def test_real_probe_reports_true_when_fake_torch_has_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(is_available=lambda: True))
    assert _torch_cuda_available() is True


def test_real_probe_reports_false_when_fake_torch_lacks_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(is_available=lambda: False))
    assert _torch_cuda_available() is False


def test_real_probe_swallows_torch_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom() -> bool:
        raise RuntimeError("driver error")

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(is_available=_boom))
    assert _torch_cuda_available() is False
