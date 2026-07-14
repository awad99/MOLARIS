"""molaris-generate — candidate generation with hard filters and uncertainty.

A validity-preserving genetic optimizer searches chemical space; a composed
scoring function ranks by activity ± uncertainty, QED, and SA; a hard filter
chain enforces validity/PAINS/Brenk/property constraints. Campaigns emit ranked
:class:`CandidateMolecule`s, each carrying uncertainty (N-2) and the mandatory
non-medical caveat (N-7).
"""

from __future__ import annotations

from molaris_generate.campaign import Campaign, CampaignResult, CampaignSpec
from molaris_generate.candidate import CAVEAT, CandidateMolecule
from molaris_generate.filters import FilterChain, FilterOutcome
from molaris_generate.optimizers import GeneticOptimizer, OptimizationResult
from molaris_generate.scoring import ScoreWeights, ScoringFunction

__version__ = "0.1.0"

__all__ = [
    "CAVEAT",
    "Campaign",
    "CampaignResult",
    "CampaignSpec",
    "CandidateMolecule",
    "FilterChain",
    "FilterOutcome",
    "GeneticOptimizer",
    "OptimizationResult",
    "ScoreWeights",
    "ScoringFunction",
    "__version__",
]
