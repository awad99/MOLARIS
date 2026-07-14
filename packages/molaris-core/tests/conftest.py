"""Shared test fixtures for molaris-core."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _clean_molaris_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate every test from host ``MOLARIS_*`` environment variables."""
    for key in list(os.environ):
        if key.startswith("MOLARIS_"):
            monkeypatch.delenv(key, raising=False)
