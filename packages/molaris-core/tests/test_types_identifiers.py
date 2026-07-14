"""Tests for domain identifier value objects."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from molaris_core.errors import ValidationError
from molaris_core.types.identifiers import SELFIES, SMILES, MolId, Seed


class TestSMILES:
    def test_valid_and_str_subclass(self) -> None:
        s = SMILES("CCO")
        assert s == "CCO"
        assert isinstance(s, str)

    def test_strips_whitespace(self) -> None:
        assert SMILES("  CCO  ") == "CCO"

    @pytest.mark.parametrize("bad", ["", "   "])
    def test_empty_rejected(self, bad: str) -> None:
        with pytest.raises(ValidationError):
            SMILES(bad)

    def test_non_string_rejected(self) -> None:
        with pytest.raises(ValidationError):
            SMILES(123)  # type: ignore[arg-type]


class TestSELFIES:
    def test_valid(self) -> None:
        assert SELFIES("[C][C][O]") == "[C][C][O]"

    def test_strips(self) -> None:
        assert SELFIES("  [C]  ") == "[C]"

    @pytest.mark.parametrize("bad", ["", "CCO", "[C]x"])
    def test_bracket_grammar_enforced(self, bad: str) -> None:
        with pytest.raises(ValidationError):
            SELFIES(bad)

    def test_non_string_rejected(self) -> None:
        with pytest.raises(ValidationError):
            SELFIES(None)  # type: ignore[arg-type]


class TestMolId:
    def test_valid(self) -> None:
        assert str(MolId("anything-nonempty")) == "anything-nonempty"

    def test_empty_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MolId("  ")

    def test_from_inchikey_valid(self) -> None:
        key = "BQJCRHHNABKAKU-KBQPJGBKSA-N"
        assert MolId.from_inchikey(key).value == key

    @pytest.mark.parametrize("bad", ["not-a-key", "TOOSHORT-AAA-N", 123])
    def test_from_inchikey_invalid(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            MolId.from_inchikey(bad)  # type: ignore[arg-type]

    def test_is_hashable_and_frozen(self) -> None:
        mid = MolId("x")
        assert mid in {MolId("x")}
        with pytest.raises(AttributeError):
            mid.value = "y"  # type: ignore[misc]


class TestSeed:
    def test_valid_and_int(self) -> None:
        assert int(Seed(42)) == 42

    @pytest.mark.parametrize("bad", [-1, 2**32])
    def test_range_enforced(self, bad: int) -> None:
        with pytest.raises(ValidationError):
            Seed(bad)

    def test_bool_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Seed(True)  # type: ignore[arg-type]

    def test_non_int_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Seed(1.5)  # type: ignore[arg-type]

    def test_derive_is_deterministic(self) -> None:
        assert Seed(7).derive("split") == Seed(7).derive("split")

    def test_derive_varies_by_label(self) -> None:
        assert Seed(7).derive("a") != Seed(7).derive("b")

    def test_derive_in_range(self) -> None:
        child = Seed(7).derive("x")
        assert 0 <= child.value < 2**32

    def test_derive_requires_label(self) -> None:
        with pytest.raises(ValidationError):
            Seed(1).derive("")

    @given(value=st.integers(min_value=0, max_value=2**32 - 1), label=st.text(min_size=1))
    def test_derive_stable_property(self, value: int, label: str) -> None:
        assert Seed(value).derive(label) == Seed(value).derive(label)
