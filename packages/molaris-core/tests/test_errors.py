"""Tests for the typed exception hierarchy."""

from __future__ import annotations

import pytest

from molaris_core.errors import (
    ChemistryError,
    ComputeError,
    MolarisError,
    RegistryError,
    SafetyPolicyError,
    ValidationError,
)

_SUBCLASSES = [
    ValidationError,
    ChemistryError,
    ComputeError,
    RegistryError,
    SafetyPolicyError,
]


@pytest.mark.parametrize("cls", _SUBCLASSES)
def test_every_error_is_a_molaris_error(cls: type[MolarisError]) -> None:
    assert issubclass(cls, MolarisError)
    with pytest.raises(MolarisError):
        raise cls()


@pytest.mark.parametrize("cls", [MolarisError, *_SUBCLASSES])
def test_default_message_used_when_omitted(cls: type[MolarisError]) -> None:
    err = cls()
    assert err.message == cls.default_message
    assert str(err) == cls.default_message


def test_custom_message_overrides_default() -> None:
    err = ValidationError("bad thing")
    assert err.message == "bad thing"
    assert str(err) == "bad thing"


def test_context_is_rendered_and_sorted() -> None:
    err = ComputeError("boom", context={"b": 2, "a": 1})
    rendered = str(err)
    assert rendered == "boom (a=1, b=2)"
    assert err.context == {"a": 1, "b": 2}


def test_context_defaults_to_empty_dict() -> None:
    err = MolarisError("x")
    assert err.context == {}


def test_repr_roundtrips_key_fields() -> None:
    err = RegistryError("nope", context={"sha256": "abc"})
    text = repr(err)
    assert "RegistryError" in text
    assert "nope" in text
    assert "sha256" in text


def test_can_catch_specific_then_general() -> None:
    with pytest.raises(SafetyPolicyError):
        raise SafetyPolicyError("blocked")
