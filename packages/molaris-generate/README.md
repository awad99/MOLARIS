# molaris-generate

Candidate generation. A validity-preserving `GeneticOptimizer` (SELFIES-based,
no training needed) searches chemical space; a composed `ScoringFunction`
(activity ± uncertainty, QED, SA penalty) ranks candidates; a hard `Filter`
chain (validity + PAINS + Brenk + property ranges) enforces constraints. Every
`CandidateMolecule` carries the predictor's uncertainty and a non-medical caveat
(N-2/N-7).
