# MOLARIS

**Molecular Oncology Lead-Analog Research & In-silico Screening Platform**

A computational research platform for **hypothesis generation** of novel small
molecules relevant to pancreatic ductal adenocarcinoma (PDAC) research.

> ⚠️ **Intended-use / responsible-use.** MOLARIS is **not a medical device.** It
> does not and must not diagnose disease, recommend or validate treatment, or
> claim clinical efficacy or a "cure." Every output is a **computational
> prediction carrying quantified uncertainty** and requires independent wet-lab
> and expert validation. See `MOLARIS_SRS.md` §19.7 and Appendix B (N-1…N-7).

## Status

Early implementation. We are building the SRS's **walking skeleton** first —
a runnable, CPU-only vertical slice (`ingest → train → evaluate → generate →
view a candidate`) on tiny fixtures — then deepening each stage. See the
implementation plan for scope and phasing.

**Phase 0 (current): Foundations.** Monorepo, tooling, CI, and the
`molaris-core` package (config, logging, errors, domain types, telemetry,
storage, device).

## Layout

```
apps/        # deployables (api, worker, web) — scaffolded, built later
packages/    # versioned Python packages (the reusable science + platform)
configs/     # composable configuration tree
infra/       # docker / k8s / terraform / observability / ci (scaffolded)
docs/adr/    # architecture decision records
tests/       # cross-service e2e / integration / fixtures
```

Packages depend only on packages *below* them in the DAG (§3.0); the ordering
is enforced in CI by `import-linter`.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
uv sync          # create the workspace venv with all dev tools
just check       # ruff + mypy + import-linter + pytest (the CI gate)
```

Individual steps: `just fmt`, `just lint`, `just types`, `just imports`,
`just test` (Windows: `just` uses PowerShell; a `Makefile` mirror is provided
for POSIX).

## Design invariants (enforced structurally, not by review)

- **Reproducibility (N-3):** every run captures config + seed + code commit +
  input hashes; artifacts are content-addressed.
- **Mandatory uncertainty (N-2):** `molaris_core.Prediction[T]` cannot be
  constructed without an uncertainty and an explicit calibration reference.
- **Validity at the boundary (N-4):** nothing becomes a `Molecule` until it
  passes cheminformatics standardization/validation (`molaris-chem`).
- **Backend-agnostic model layer:** architectures plug in behind a `Model` ABC +
  `Featurizer` protocol + registry without changing the training pipeline
  (ADR-0002).
- **Responsible use (N-1/N-7):** candidates and reports carry a
  non-medical-claims caveat; generation objectives are scoped to benign proxies.