# ADR-0001: Architecture baseline — modular monolith, walking-skeleton-first, local-now/cloud-ready

- **Status:** Accepted
- **Date:** 2026-07-09
- **Deciders:** Chief Software Architect, Platform/SRE Lead, ML Research Lead
- **Related:** `MOLARIS_SRS.md` §1, §3, §4, §21, §39; ADR-0002

## Context

MOLARIS is specified (SRS) as a large platform: ~13 Python packages, 3 apps, and
cloud infrastructure. Building it all before anything runs would defer risk and
feedback for months, and the research-grade components (`molaris-models`,
`molaris-generate`) cannot be fully specified up front. We also need to develop
and iterate on ordinary hardware today, while not painting ourselves into a
corner that blocks the specified cloud/GPU deployment later.

## Decision

We will build MOLARIS as a **modular monolith of versioned Python packages**
composed by a small number of deployables, and we will:

1. **Deliver a walking skeleton first** (SRS §39): a runnable, CPU-only vertical
   slice — `ingest → train → evaluate → generate → view a candidate` on tiny
   fixtures — before deepening any single component.
2. **Enforce the package dependency DAG** (SRS §3.0) in CI via `import-linter`,
   so the layering cannot rot as the codebase grows.
3. **Develop local-now, cloud-ready-later.** Every environment-specific concern
   sits behind a swappable seam:

   | Concern | Local now | Later (drop-in) |
   |---|---|---|
   | Artifact/object store | `LocalFileStore` | `S3Store` / MinIO |
   | Metadata/catalog | SQLite (SQLAlchemy) | Postgres (+pgvector) |
   | Experiment tracking | `FileBackend` | MLflow / W&B |
   | Compute dispatch | in-process call | Celery / Ray task |
   | Device | `cpu` | `cuda` |

4. **Standardize tooling once** at the workspace root: `uv` workspace, `ruff`
   (lint + format), `mypy --strict`, `pytest` with a coverage gate,
   `import-linter`, and `pre-commit` — all run in CI.

## Consequences

- **Positive:** value and integration risk are proven end-to-end early; the
  layering is machine-enforced; contributors get one consistent toolchain; the
  cloud migration is configuration, not a rewrite.
- **Negative / costs:** the seam abstractions add a little indirection now for
  backends we do not yet run; discipline is required to keep "local" code paths
  from assuming a single backend.
- **Follow-ups:** ADR-0002 (model layer). Per-backend ADRs when S3/Postgres/
  MLflow/Ray are actually adopted.

## Alternatives considered

- **Microservices from day one** — rejected: operational overhead and network
  boundaries before we understand the domain; the SRS itself argues for
  isolating only the compute plane.
- **Cloud-first (Docker/K8s/CUDA immediately)** — rejected: blocks local
  iteration and front-loads infra cost before the science is proven.
- **Build breadth-first (finish each package fully before the next)** — rejected:
  defers the end-to-end proof that de-risks the project (SRS §39).
