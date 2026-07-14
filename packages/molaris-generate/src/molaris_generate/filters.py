"""Hard-constraint filter chain for generated molecules (N-7).

These are *hard* constraints: a molecule that trips any of them is rejected
outright and never becomes a candidate. Structural alerts (PAINS/Brenk) and
property ranges are enforced through the ``molaris-chem`` boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from molaris_chem import (
    Molecule,
    PropertyRange,
    brenk_filter,
    pains_filter,
    property_filter,
)

__all__ = ["FilterChain", "FilterOutcome"]


@dataclass(frozen=True, slots=True)
class FilterOutcome:
    """Whether a molecule cleared every hard filter, and if not, why."""

    passed: bool
    failures: tuple[str, ...] = field(default_factory=tuple)


class FilterChain:
    """A configurable chain of hard structural/property filters."""

    def __init__(
        self,
        *,
        use_pains: bool = True,
        use_brenk: bool = True,
        property_range: PropertyRange | None = None,
    ) -> None:
        self._use_pains = use_pains
        self._use_brenk = use_brenk
        self._property_range = property_range or PropertyRange()

    def check(self, molecule: Molecule) -> FilterOutcome:
        failures: list[str] = []
        if self._use_pains:
            result = pains_filter(molecule)
            if not result.passed:
                failures.append(f"PAINS: {', '.join(result.reasons)}")
        if self._use_brenk:
            result = brenk_filter(molecule)
            if not result.passed:
                failures.append(f"Brenk: {', '.join(result.reasons)}")
        prop = property_filter(molecule, self._property_range)
        if not prop.passed:
            failures.append(f"property: {', '.join(prop.reasons)}")
        return FilterOutcome(passed=not failures, failures=tuple(failures))

    def passes(self, molecule: Molecule) -> bool:
        return self.check(molecule).passed
