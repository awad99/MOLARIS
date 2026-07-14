"""Smoke tests for the top-level public API surface."""

from __future__ import annotations

import importlib

import molaris_core


def test_version_is_exposed() -> None:
    assert isinstance(molaris_core.__version__, str)
    assert molaris_core.__version__


def test_all_exports_are_importable() -> None:
    module = importlib.import_module("molaris_core")
    for name in module.__all__:
        assert hasattr(module, name), f"missing export: {name}"


def test_key_symbols_present() -> None:
    for name in ("Prediction", "SMILES", "Settings", "LocalFileStore", "resolve_device"):
        assert name in molaris_core.__all__
