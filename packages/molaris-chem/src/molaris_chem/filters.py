"""Structural-alert and property filters (responsible-use, N-7).

PAINS and Brenk alerts flag promiscuous / undesirable substructures; the
property filter enforces hard drug-likeness ranges. Each filter returns a
:class:`FilterResult` (``passed`` plus the specific alerts/violations), so a
generation campaign can both *reject* a molecule and *explain* why.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from molaris_chem.descriptors import lipinski
from molaris_chem.molecule import Molecule

if TYPE_CHECKING:  # pragma: no cover
    from rdkit.Chem.FilterCatalog import FilterCatalog

__all__ = [
    "FilterResult",
    "PropertyRange",
    "brenk_filter",
    "pains_filter",
    "property_filter",
]

CatalogName = Literal["PAINS", "BRENK"]


@dataclass(frozen=True, slots=True)
class FilterResult:
    """Outcome of applying a filter to a molecule.

    ``passed`` is ``True`` when the molecule is *acceptable* (no alerts / no
    violations). ``reasons`` names the specific alerts or property violations.
    """

    name: str
    passed: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)


@lru_cache(maxsize=4)
def _catalog(name: CatalogName) -> FilterCatalog:
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

    params = FilterCatalogParams()
    catalogs = {
        "PAINS": FilterCatalogParams.FilterCatalogs.PAINS,
        "BRENK": FilterCatalogParams.FilterCatalogs.BRENK,
    }
    params.AddCatalog(catalogs[name])
    return FilterCatalog(params)


def _alert_filter(mol: Molecule, name: CatalogName) -> FilterResult:
    catalog = _catalog(name)
    matches = catalog.GetMatches(mol.rdkit_mol)
    reasons = tuple(sorted({m.GetDescription() for m in matches}))
    return FilterResult(name=name, passed=len(reasons) == 0, reasons=reasons)


def pains_filter(mol: Molecule) -> FilterResult:
    """Reject molecules matching a PAINS structural alert."""
    return _alert_filter(mol, "PAINS")


def brenk_filter(mol: Molecule) -> FilterResult:
    """Reject molecules matching a Brenk structural alert."""
    return _alert_filter(mol, "BRENK")


@dataclass(frozen=True, slots=True)
class PropertyRange:
    """Inclusive hard bounds on drug-likeness properties.

    Defaults are permissive lead-like ranges; a campaign may tighten them.
    """

    min_mw: float = 100.0
    max_mw: float = 600.0
    min_logp: float = -3.0
    max_logp: float = 6.0
    max_h_donors: int = 5
    max_h_acceptors: int = 10


def property_filter(mol: Molecule, bounds: PropertyRange | None = None) -> FilterResult:
    """Enforce hard property ranges (Lipinski-derived) on a molecule."""
    bounds = bounds or PropertyRange()
    report = lipinski(mol)
    reasons: list[str] = []
    if not (bounds.min_mw <= report.molecular_weight <= bounds.max_mw):
        reasons.append(
            f"mw={report.molecular_weight:.1f} out of [{bounds.min_mw}, {bounds.max_mw}]"
        )
    if not (bounds.min_logp <= report.logp <= bounds.max_logp):
        reasons.append(f"logp={report.logp:.2f} out of [{bounds.min_logp}, {bounds.max_logp}]")
    if report.h_bond_donors > bounds.max_h_donors:
        reasons.append(f"hbd={report.h_bond_donors} > {bounds.max_h_donors}")
    if report.h_bond_acceptors > bounds.max_h_acceptors:
        reasons.append(f"hba={report.h_bond_acceptors} > {bounds.max_h_acceptors}")
    return FilterResult(name="property_range", passed=not reasons, reasons=tuple(reasons))


def passes_all(mol: Molecule, filters: Sequence[str] = ("PAINS", "BRENK", "property")) -> bool:
    """Convenience: True iff the molecule passes every named filter."""
    checks = {
        "PAINS": lambda: pains_filter(mol).passed,
        "BRENK": lambda: brenk_filter(mol).passed,
        "property": lambda: property_filter(mol).passed,
    }
    return all(checks[name]() for name in filters)
