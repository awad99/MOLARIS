# Architecture Decision Records (ADRs)

We record every architecturally significant decision as a short, numbered,
immutable document. A decision is "significant" if it is costly to reverse or
shapes how other code must be written (dependencies, boundaries, data model,
security posture, build/deploy).

## Process

1. Copy `template.md` to `NNNN-short-title.md` (next number, zero-padded).
2. Fill it in; open a PR. ADRs are reviewed by `@molaris/architecture`
   (see `CODEOWNERS`).
3. Once merged, an ADR is **immutable**. To change a decision, write a new ADR
   that supersedes it and update the older ADR's status to `Superseded by NNNN`.

## Status values

`Proposed` · `Accepted` · `Superseded by NNNN` · `Deprecated`

## Index

| ADR | Title | Status |
|-----|-------|--------|
| [0001](0001-architecture-baseline.md) | Architecture baseline: modular monolith, walking-skeleton-first, local-now/cloud-ready | Accepted |
| [0002](0002-model-layer-plugin-architecture.md) | Backend-agnostic model layer (Model ABC + Featurizer + registry) | Accepted (design) |
