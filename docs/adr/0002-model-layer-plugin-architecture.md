# ADR-0002: Backend-agnostic model layer (Model ABC + Featurizer protocol + registry)

- **Status:** Accepted (design) — implemented in Phase 2 (`molaris-models`, `molaris-train`)
- **Date:** 2026-07-09
- **Deciders:** ML Research Lead, Chief Software Architect
- **Related:** `MOLARIS_SRS.md` §3.4, §3.5, §11; ADR-0001

## Context

The model portfolio (SRS §3.4) spans architectures with **incompatible input
representations**: fingerprint MLPs consume bit vectors, GNNs/D-MPNN consume
molecular graphs, MolFormer/ChemBERTa consume tokenized SMILES, and diffusion/3D
generators consume conformers. We will start with a single Fingerprint-MLP
backend, but the training/eval/generate pipelines and public interfaces must not
change when we later add GNNs, Graph Transformers, MolFormer, diffusion models,
or architectures we have not thought of yet. If the training pipeline knows any
concrete input shape, it is not actually pluggable.

## Decision

We will make the model layer backend-agnostic through **three seams**:

1. **`Model` ABC** — every backend implements `forward(batch) -> ModelOutput`,
   `predict_with_uncertainty`, `save`/`load`/`from_pretrained`, `summary`,
   `num_parameters`, plus declarative metadata: `task`
   (regression/classification/generation), `family` (PREDICTOR/GENERATOR), and a
   **`featurizer`** handle. Callers depend only on this ABC — never on a concrete
   class or tensor shape.

2. **`Featurizer` protocol** — decouples input representation from the pipeline:
   `featurize(Molecule) -> Representation` and `collate(list) -> Batch`. The
   trainer/datamodule builds its `DataLoader` from `model.featurizer`, so a
   fingerprint vector, a graph, tokens, or conformers all flow through the *same*
   orchestration.

3. **`ModelRegistry`** — decorator + entry-point registration and config-driven
   build (`ModelRegistry.build(name, cfg)` / Hydra `_target_`). New architectures
   — in-tree or shipped as a separate pip package — register themselves and
   become selectable **by config alone**; nothing in `train`/`eval`/`generate`/
   `cli` changes.

On the training side, `Trainer.fit(model, dataset, config)` dispatches to a
generic Lightning **task-module** selected by `model.task`. A new *backbone*
needs zero trainer changes; a genuinely new *objective* (e.g. diffusion
denoising) is added as a **registered task-module**, never an edit to `Trainer`.

The seam is validated by **tests, not just interfaces**: a shared *conformance
suite* runs against every registered backend, and a *backend-swap test* trains a
deliberately graph-shaped fake backend through the unchanged pipeline.

## Consequences

- **Positive:** new architectures are additive and config-selectable; backward
  compatibility for existing pipelines is structural; a non-`torch` backend
  (`RandomForestQSAR`) keeps the ABC honest.
- **Negative / costs:** the featurizer/registry indirection is more up-front
  design than a hard-coded MLP; the `Batch`/`ModelOutput` contracts must be
  general enough for graphs/tokens/conformers without becoming a leaky "anything"
  type.
- **Follow-ups:** implement in Phase 2 with Fingerprint-MLP as the reference
  backend; add graph/token/diffusion backends behind the featurizer seams.

## Alternatives considered

- **One concrete model class, refactor later** — rejected: the input-representation
  differences make "later" a rewrite of the training pipeline.
- **Featurization owned by the datamodule (not the model)** — rejected: the model
  and its required representation are inseparable; coupling them prevents mismatched
  featurizer/model pairings.
