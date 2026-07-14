"""Campaign orchestration: search → score → filter → ranked candidates.

A campaign runs the genetic optimizer against a predictor-backed scoring
function, applies the hard-constraint filter chain, and emits ranked
:class:`CandidateMolecule`s — each carrying uncertainty (N-2) and the caveat
(N-7). The whole thing is deterministic under ``spec.seed``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from molaris_chem import Molecule, PropertyRange
from molaris_generate.candidate import CandidateMolecule
from molaris_generate.filters import FilterChain
from molaris_generate.optimizers import GeneticOptimizer
from molaris_generate.scoring import ScoreWeights, ScoringFunction
from molaris_models import Model

__all__ = ["Campaign", "CampaignResult", "CampaignSpec"]


@dataclass(frozen=True, slots=True)
class CampaignSpec:
    """Everything needed to reproduce a generation campaign."""

    n_candidates: int = 10
    population_size: int = 40
    generations: int = 8
    mutation_rate: float = 0.5
    seed: int = 0
    maximize_activity: bool = True
    weights: ScoreWeights = field(default_factory=ScoreWeights)
    property_range: PropertyRange = field(default_factory=PropertyRange)
    use_pains: bool = True
    use_brenk: bool = True


@dataclass(frozen=True, slots=True)
class CampaignResult:
    """The ranked candidates plus reproducibility bookkeeping."""

    candidates: tuple[CandidateMolecule, ...]
    n_evaluated: int
    n_rejected: int
    seed: int
    history: tuple[float, ...] = field(default_factory=tuple)

    @property
    def top(self) -> CandidateMolecule | None:
        return self.candidates[0] if self.candidates else None


class Campaign:
    """Drive a full generation campaign for one predictor."""

    def __init__(self, predictor: Model, spec: CampaignSpec | None = None) -> None:
        self.predictor = predictor
        self.spec = spec or CampaignSpec()

    def run(self, seeds: Sequence[Molecule]) -> CampaignResult:
        spec = self.spec
        scoring = ScoringFunction(
            self.predictor, weights=spec.weights, maximize_activity=spec.maximize_activity
        )
        optimizer = GeneticOptimizer(
            population_size=spec.population_size,
            generations=spec.generations,
            mutation_rate=spec.mutation_rate,
            seed=spec.seed,
        )
        result = optimizer.optimize(seeds, scoring.objective)
        filters = FilterChain(
            use_pains=spec.use_pains,
            use_brenk=spec.use_brenk,
            property_range=spec.property_range,
        )

        candidates: list[CandidateMolecule] = []
        rejected = 0
        seen: set[str] = set()
        for molecule, _score in result.ranked:
            if molecule.inchikey in seen:
                continue
            seen.add(molecule.inchikey)
            if not filters.passes(molecule):
                rejected += 1
                continue
            total, breakdown, prediction = scoring.evaluate(molecule)
            candidates.append(
                CandidateMolecule(
                    molecule=molecule,
                    score=total,
                    prediction=prediction,
                    score_breakdown=breakdown,
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return CampaignResult(
            candidates=tuple(candidates[: spec.n_candidates]),
            n_evaluated=len(result.ranked),
            n_rejected=rejected,
            seed=spec.seed,
            history=result.history,
        )
