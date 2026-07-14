"""Generator backends — named seams, implementations deferred.

Candidate *generation* in the walking skeleton is done by the training-free
:class:`~molaris_generate.GeneticOptimizer`, so no trained generator backend is
required yet. The generator seam is frozen here so learned generators
(``SmilesRNN``, ``JunctionTreeVAE``, ``GraphAF``, ``EquivariantDiffusionGenerator``)
plug into the same ``Model`` contract (``family = GENERATOR``) later without
touching callers.
"""

from __future__ import annotations

__all__: list[str] = []
