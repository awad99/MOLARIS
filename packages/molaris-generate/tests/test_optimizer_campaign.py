"""Tests for the genetic optimizer and full campaign."""

from __future__ import annotations

from molaris_chem import Molecule, qed, standardize
from molaris_generate import Campaign, CampaignSpec, FilterChain, GeneticOptimizer
from molaris_models import DeepEnsemblePredictor


def test_optimizer_improves_toy_landscape() -> None:
    # Grow a single-carbon seed to maximize heavy-atom count.
    opt = GeneticOptimizer(population_size=20, generations=6, seed=1)
    result = opt.optimize([standardize("C")], lambda m: float(m.num_atoms))
    assert result.history[-1] > result.history[0]
    assert result.best is not None


def test_optimizer_is_reproducible_under_seed(seeds: list[Molecule]) -> None:
    a = GeneticOptimizer(population_size=15, generations=4, seed=3).optimize(seeds, qed)
    b = GeneticOptimizer(population_size=15, generations=4, seed=3).optimize(seeds, qed)
    assert [m.inchikey for m, _ in a.ranked] == [m.inchikey for m, _ in b.ranked]


def test_optimizer_returns_only_valid_molecules(seeds: list[Molecule]) -> None:
    result = GeneticOptimizer(population_size=15, generations=3, seed=0).optimize(seeds, qed)
    assert all(isinstance(m, Molecule) for m, _ in result.ranked)
    # Hall of fame is deduplicated by identity.
    keys = [m.inchikey for m, _ in result.ranked]
    assert len(keys) == len(set(keys))


def test_campaign_yields_filtered_uncertainty_tagged_candidates(
    predictor: DeepEnsemblePredictor, seeds: list[Molecule]
) -> None:
    spec = CampaignSpec(n_candidates=5, population_size=25, generations=5, seed=0)
    result = Campaign(predictor, spec).run(seeds)
    assert len(result.candidates) >= 1
    chain = FilterChain()
    for candidate in result.candidates:
        # N-7: no candidate violates a hard filter.
        assert chain.passes(candidate.molecule)
        # N-2: every candidate carries uncertainty.
        assert candidate.prediction.uncertainty >= 0.0
        # N-7: every candidate carries the caveat.
        assert candidate.caveat.strip()


def test_campaign_is_reproducible_under_seed(
    predictor: DeepEnsemblePredictor, seeds: list[Molecule]
) -> None:
    spec = CampaignSpec(n_candidates=5, population_size=25, generations=5, seed=0)
    a = Campaign(predictor, spec).run(seeds)
    b = Campaign(predictor, spec).run(seeds)
    assert a.top is not None and b.top is not None
    assert a.top.molecule.inchikey == b.top.molecule.inchikey
    assert a.n_evaluated == b.n_evaluated
    assert a.n_rejected == b.n_rejected


def test_campaign_summary_counts_are_consistent(
    predictor: DeepEnsemblePredictor, seeds: list[Molecule]
) -> None:
    result = Campaign(predictor, CampaignSpec(population_size=20, generations=3, seed=0)).run(seeds)
    assert result.n_evaluated >= len(result.candidates)
    assert result.n_rejected >= 0
    assert result.seed == 0
