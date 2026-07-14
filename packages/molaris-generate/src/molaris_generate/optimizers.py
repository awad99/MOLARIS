"""A validity-preserving genetic optimizer over SELFIES.

SELFIES strings are mutated and recombined at the token level; because *every*
SELFIES decodes to a syntactically valid molecule, the search never wastes
effort on unparseable strings. Each offspring still passes the N-4 boundary
(``standardize``) before entering the population, so only genuine molecules
survive. The search is fully seeded — no global RNG — so a campaign reproduces
byte-for-byte.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from molaris_chem import Molecule, from_selfies
from molaris_core.errors import ChemistryError

__all__ = ["GeneticOptimizer", "OptimizationResult"]

Objective = Callable[[Molecule], float]


@lru_cache(maxsize=1)
def _alphabet() -> tuple[str, ...]:
    import selfies as sf

    return tuple(sorted(sf.get_semantic_robust_alphabet()))


def _tokens(selfies_str: str) -> list[str]:
    import selfies as sf

    return list(sf.split_selfies(selfies_str))


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Ranked survivors plus the best-score trajectory over generations."""

    ranked: tuple[tuple[Molecule, float], ...]
    history: tuple[float, ...] = field(default_factory=tuple)

    @property
    def best(self) -> tuple[Molecule, float] | None:
        return self.ranked[0] if self.ranked else None


class GeneticOptimizer:
    """Token-level GA over SELFIES with elitist selection."""

    def __init__(
        self,
        *,
        population_size: int = 40,
        generations: int = 8,
        mutation_rate: float = 0.5,
        elite_fraction: float = 0.3,
        max_tokens: int = 40,
        seed: int = 0,
    ) -> None:
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elite_fraction = elite_fraction
        self.max_tokens = max_tokens
        self.seed = seed

    def _mutate(self, tokens: list[str], rng: random.Random) -> list[str]:
        alphabet = _alphabet()
        tokens = list(tokens)
        if not tokens:
            return [rng.choice(alphabet)]
        roll = rng.random()
        i = rng.randrange(len(tokens))
        if roll < 0.4:
            tokens[i] = rng.choice(alphabet)
        elif roll < 0.7 and len(tokens) < self.max_tokens:
            tokens.insert(i, rng.choice(alphabet))
        elif len(tokens) > 1:
            tokens.pop(i)
        return tokens

    @staticmethod
    def _crossover(a: list[str], b: list[str], rng: random.Random) -> list[str]:
        if not a or not b:
            return list(a or b)
        cut_a = rng.randint(1, len(a))
        cut_b = rng.randint(0, len(b))
        return a[:cut_a] + b[cut_b:]

    def _decode(self, tokens: Sequence[str]) -> Molecule | None:
        if not tokens:
            return None
        try:
            return from_selfies("".join(tokens))
        except ChemistryError:
            return None

    def _seed_population(
        self,
        seeds: Sequence[Molecule],
        rng: random.Random,
    ) -> dict[str, list[str]]:
        """Build the initial token pools keyed by canonical SMILES (dedup)."""
        pool: dict[str, list[str]] = {}
        for mol in seeds:
            try:
                toks = _tokens(str(mol.to_selfies()))
            except ChemistryError:
                continue
            pool[str(mol.canonical_smiles)] = toks
        # Grow to the target size by mutating existing members.
        seed_tokens = list(pool.values()) or [[rng.choice(_alphabet())]]
        while len(pool) < self.population_size:
            parent = seed_tokens[rng.randrange(len(seed_tokens))]
            child = self._mutate(parent, rng)
            child_mol = self._decode(child)
            if child_mol is not None:
                pool[str(child_mol.canonical_smiles)] = _tokens(str(child_mol.to_selfies()))
            if len(seed_tokens) < self.population_size * 2:
                seed_tokens.append(child)
        return pool

    def optimize(self, seeds: Sequence[Molecule], objective: Objective) -> OptimizationResult:
        """Evolve ``seeds`` to maximize ``objective``; return the ranked hall of fame.

        Every molecule scored during the search is retained in a hall of fame
        (deduplicated by identity), so the result reflects the *best molecules
        found anywhere in the trajectory* — not just the final generation.
        """
        rng = random.Random(self.seed)
        population = self._seed_population(seeds, rng)
        n_elite = max(2, int(self.elite_fraction * self.population_size))
        history: list[float] = []
        hall: dict[str, tuple[Molecule, float]] = {}

        for _ in range(self.generations + 1):
            scored = self._score_population(population, objective)
            for mol, value in scored:
                key = mol.inchikey
                if key not in hall or value > hall[key][1]:
                    hall[key] = (mol, value)
            history.append(scored[0][1] if scored else float("-inf"))
            population = self._breed(scored[:n_elite], rng)

        ranked = sorted(hall.values(), key=lambda pair: pair[1], reverse=True)
        return OptimizationResult(ranked=tuple(ranked), history=tuple(history))

    def _score_population(
        self,
        population: dict[str, list[str]],
        objective: Objective,
    ) -> list[tuple[Molecule, float]]:
        scored: list[tuple[Molecule, float]] = []
        for tokens in population.values():
            mol = self._decode(tokens)
            if mol is None:
                continue
            scored.append((mol, objective(mol)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored

    def _breed(
        self, elites: list[tuple[Molecule, float]], rng: random.Random
    ) -> dict[str, list[str]]:
        elite_tokens = [_tokens(str(mol.to_selfies())) for mol, _ in elites]
        next_pop: dict[str, list[str]] = {
            str(mol.canonical_smiles): _tokens(str(mol.to_selfies())) for mol, _ in elites
        }
        guard = 0
        max_guard = self.population_size * 20
        while len(next_pop) < self.population_size and guard < max_guard:
            guard += 1
            parent_a = elite_tokens[rng.randrange(len(elite_tokens))]
            parent_b = elite_tokens[rng.randrange(len(elite_tokens))]
            child = self._crossover(parent_a, parent_b, rng)
            if rng.random() < self.mutation_rate:
                child = self._mutate(child, rng)
            mol = self._decode(child)
            if mol is not None:
                next_pop.setdefault(str(mol.canonical_smiles), _tokens(str(mol.to_selfies())))
        return next_pop
