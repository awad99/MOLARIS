# MOLARIS — Software Requirements Specification (SRS)

**Molecular Oncology Lead-Analog Research & In-silico Screening Platform**
An AI research platform for the computational hypothesis generation of novel small molecules relevant to pancreatic ductal adenocarcinoma (PDAC) research.

---

## Document Control

| Field | Value |
|---|---|
| Document title | MOLARIS Platform — Software Requirements Specification |
| Version | 1.0.0 (pre-implementation baseline) |
| Status | Approved for implementation planning |
| Classification | Internal — Research Engineering |
| Owning function | Computational Discovery Engineering |
| Author role | Chief Software Architect / Principal Research Engineer |
| Reviewers | ML Research Lead, Computational Chemistry Lead, Platform/SRE Lead, Security Lead, Scientific Advisory Board |
| Intended audience | Engineering, ML research, computational chemistry, DevOps/SRE, QA, scientific reviewers |

### Scope & Intended-Use Statement (Normative)

MOLARIS is a **computational research platform for hypothesis generation only.** It generates, ranks, and explains *candidate* small-molecule structures and predicted properties to support academic and preclinical *research* into PDAC biology and chemistry.

MOLARIS **is not a medical device.** It **must not**, and is architecturally constrained so as not to, claim to: diagnose disease; recommend, plan, or validate any treatment or therapy; assert clinical efficacy or safety in humans or animals; or claim to "discover a cure." Every model output is a **computational prediction carrying quantified uncertainty** and must be presented as such. All scientific conclusions require independent wet-lab and expert validation outside this platform. This constraint is a **first-class functional requirement** enforced in the data model, the API contract, the UI, and the report-generation subsystem (see §19.7 *Responsible-Use & Claims Governance*).

---

## Table of Contents

1. [Overall System Architecture](#1-overall-system-architecture)
2. [Software Module Catalog](#2-software-module-catalog)
3. [Internal Packages](#3-internal-packages)
4. [Folder Hierarchy](#4-folder-hierarchy)
5. [Backend Architecture](#5-backend-architecture)
6. [Frontend Architecture](#6-frontend-architecture)
7. [Database Schema](#7-database-schema)
8. [API Specification](#8-api-specification)
9. [Machine Learning Pipeline](#9-machine-learning-pipeline)
10. [Dataset Pipeline](#10-dataset-pipeline)
11. [Model Training Pipeline](#11-model-training-pipeline)
12. [Model Evaluation Pipeline](#12-model-evaluation-pipeline)
13. [Molecule Generation Pipeline](#13-molecule-generation-pipeline)
14. [Explainable AI Pipeline](#14-explainable-ai-pipeline)
15. [Experiment Tracking System](#15-experiment-tracking-system)
16. [Hyperparameter Optimization System](#16-hyperparameter-optimization-system)
17. [Logging Architecture](#17-logging-architecture)
18. [Configuration Management](#18-configuration-management)
19. [Security Architecture](#19-security-architecture)
20. [Docker Architecture](#20-docker-architecture)
21. [Deployment Architecture](#21-deployment-architecture)
22. [Testing Strategy](#22-testing-strategy)
23. [Continuous Integration Pipeline](#23-continuous-integration-pipeline)
24. [Documentation Strategy](#24-documentation-strategy)
25. [Performance Optimization Strategy](#25-performance-optimization-strategy)
26. [GPU Utilization Strategy](#26-gpu-utilization-strategy)
27. [Distributed Training Strategy](#27-distributed-training-strategy)
28. [Memory Management Strategy](#28-memory-management-strategy)
29. [Research Workflow](#29-research-workflow)
30. [Data Flow Diagrams](#30-data-flow-diagrams)
31. [UML Diagrams](#31-uml-diagrams)
32. [Sequence Diagrams](#32-sequence-diagrams)
33. [Class Diagrams](#33-class-diagrams)
34. [Entity Relationship Diagrams](#34-entity-relationship-diagrams)
35. [Technology Stack Justification](#35-technology-stack-justification)
36. [Third-Party Dependencies](#36-third-party-dependencies)
37. [Coding Standards](#37-coding-standards)
38. [Project Milestones](#38-project-milestones)
39. [Estimated Implementation Order](#39-estimated-implementation-order)
40. [Risk Analysis](#40-risk-analysis)
41. [Scalability Plan](#41-scalability-plan)
42. [Future Expansion Plan](#42-future-expansion-plan)

---

## Conventions

- **RFC 2119 keywords** (MUST/SHOULD/MAY) carry normative weight.
- **Size estimates** are given in KLOC (thousands of lines of code, implementation + tests) and are ± 40% planning figures, not commitments.
- **Complexity** is scored on a 5-point scale: `T` trivial, `L` low, `M` medium, `H` high, `R` research-grade (open-ended, requires experimentation).
- **Diagrams** are authored in [Mermaid](https://mermaid.js.org/) so they render in GitHub/GitLab and static-site generators, and version-diff cleanly.
- All chemistry outputs are **predictions with uncertainty**; the word "candidate" is used deliberately and pervasively.

## 1. Overall System Architecture

### 1.1 Architectural Philosophy

MOLARIS is a **modular monolith of Python libraries deployed as a small set of independently scalable services.** The scientific logic lives in versioned, individually testable Python packages (§3); those packages are *composed* by three deployables — an API gateway, an asynchronous compute-worker fleet, and a web client. This gives us the maintainability of a monorepo, the testability of small libraries, and the operational independence of microservices *only where it pays for itself* (GPU compute is isolated from the request/response path).

Five principles govern every downstream decision:

1. **Reproducibility is non-negotiable.** Every artifact (dataset snapshot, model checkpoint, generated molecule, figure, report) is content-addressed and traceable to the exact code commit, config, random seed, and input data hash that produced it. A result that cannot be regenerated does not exist.
2. **Separation of the interactive plane from the compute plane.** No GPU or long-running job ever executes inside an HTTP request. The API is stateless and fast; heavy work is dispatched to a queue and executed by workers.
3. **Chemistry validity is enforced at boundaries.** Nothing enters the persistence layer as a "molecule" until it has passed standardization and validity checks. Invalid SMILES never propagate.
4. **Uncertainty travels with every prediction.** The type system and schemas make it impossible to store or serve a scalar prediction without an associated uncertainty/confidence field.
5. **Safety and provenance are structural, not procedural.** Responsible-use constraints and lineage are enforced by schema and code, not by reviewer vigilance.

### 1.2 Logical Layered View

```mermaid
flowchart TB
    subgraph L0["Presentation Layer"]
        WEB["React/TypeScript SPA<br/>(molecule viewers, dashboards, run consoles)"]
        CLI["molaris-cli<br/>(scripting, CI, headless research)"]
        NB["Jupyter/Notebook clients<br/>(exploratory research)"]
    end

    subgraph L1["API / Application Layer"]
        GW["FastAPI Gateway<br/>(REST + WebSocket + GraphQL-read)"]
        AUTH["AuthN/AuthZ + RBAC"]
        ORCH["Job Orchestration Facade"]
    end

    subgraph L2["Domain / Service Layer (Python packages)"]
        CHEM["molaris-chem"]
        DATA["molaris-data"]
        MODELS["molaris-models"]
        TRAIN["molaris-train"]
        EVAL["molaris-eval"]
        GEN["molaris-generate"]
        DOCK["molaris-dock"]
        XAI["molaris-xai"]
        HPO["molaris-hpo"]
        TRACK["molaris-tracking"]
        SERVE["molaris-serving"]
        CORE["molaris-core (config, logging, errors, domain types)"]
    end

    subgraph L3["Compute Plane"]
        BROKER["Task Broker (Redis/RabbitMQ)"]
        WORKERS["Celery/Ray Worker Fleet<br/>(CPU + GPU pools)"]
        RAY["Ray Cluster (distributed train / batch inference / HPO)"]
    end

    subgraph L4["Data & Artifact Layer"]
        PG[("PostgreSQL<br/>(metadata, lineage, catalog)")]
        OBJ[("Object Store S3/MinIO<br/>(checkpoints, datasets, conformers, reports)")]
        VEC[("Vector/Fingerprint Index<br/>(similarity search)")]
        TS[("Time-series / metrics<br/>(Prometheus)")]
        REG[("Model & Dataset Registry<br/>(MLflow + DVC)")]
    end

    WEB --> GW
    CLI --> GW
    NB --> GW
    GW --> AUTH --> ORCH
    ORCH --> BROKER --> WORKERS
    WORKERS --> RAY
    ORCH -.reads.-> L2
    WORKERS --> L2
    L2 --> PG & OBJ & VEC & REG
    WORKERS --> TS
    GW --> PG & OBJ & VEC
```

### 1.3 Physical / Deployment View (summary; expanded in §21)

- **Edge:** TLS termination + WAF + rate limiting (ingress controller).
- **API tier:** N stateless FastAPI replicas behind a load balancer (HPA on RPS/latency).
- **Compute tier:** two Kubernetes node pools — a CPU pool (cheminformatics, docking, ETL) and a GPU pool (training, generative inference, GNN scoring), autoscaled independently with taints/tolerations.
- **Stateful tier:** managed PostgreSQL (primary + replica), object storage (S3 or MinIO), Redis, and a Ray head/worker set.
- **Observability tier:** Prometheus + Grafana + Loki + Tempo (OpenTelemetry traces).

### 1.4 Key Cross-Cutting Concerns

| Concern | Mechanism | Section |
|---|---|---|
| Reproducibility | Content-addressed artifacts, seed capture, DVC + MLflow lineage | §10, §15 |
| Async compute | Broker + worker fleet, idempotent tasks, job state machine | §5.4 |
| Uncertainty | Typed `Prediction[value, uncertainty]` + calibration | §12.4 |
| Security | OIDC, RBAC, tenant isolation, secrets vault, audit log | §19 |
| Config | Layered Hydra/Pydantic config, immutable per-run snapshot | §18 |
| Observability | Structured logs, metrics, distributed tracing | §17 |

### 1.5 Request/Job Lifecycle (canonical path)

1. Client authenticates (OIDC) → receives short-lived JWT.
2. Client `POST`s a **job spec** (e.g., a generation campaign) to the API.
3. API validates spec against a Pydantic schema, persists a `Job` row (state `QUEUED`), enqueues a task with an idempotency key, returns `202 Accepted` + job URI.
4. A worker claims the task, hydrates config from the immutable snapshot, executes the relevant package pipeline, streams progress events (WebSocket/Server-Sent Events) and metrics.
5. Outputs are written to the object store and registry; metadata + lineage written to PostgreSQL; job transitions `RUNNING → SUCCEEDED`/`FAILED`.
6. Client polls or subscribes; on completion, fetches artifacts through pre-signed URLs and views results (molecules, metrics, XAI, reports).

---

## 2. Software Module Catalog

MOLARIS is decomposed into **three deployable applications** (`apps/*`), **thirteen internal Python packages** (`packages/*`, detailed in §3), and **five infrastructure modules** (`infra/*`). This section states, for each *deployable application*, the required per-module analysis. Internal packages receive the same treatment in §3; the two sections together satisfy the "every module / every package" requirement.

> For **every** module and package the specification provides: **why it exists · problem solved · public interfaces · dependencies · expected size · development complexity · testing methodology.**

### 2.1 `apps/api` — API Gateway Service

- **Why it exists.** A single, stateless, secured entry point that decouples all clients from the compute plane and the domain packages. Clients should never talk to workers, the broker, or the database directly.
- **Problem solved.** Centralizes authentication, authorization, request validation, rate limiting, job orchestration, and result retrieval; provides a stable versioned contract while internals evolve.
- **Public interfaces.** REST (OpenAPI 3.1) for commands/CRUD; WebSocket/SSE for run progress; a read-only GraphQL endpoint for flexible catalog queries; health/readiness probes; Prometheus `/metrics`.
- **Dependencies.** `molaris-core`, `molaris-tracking`, `molaris-serving` (for synchronous small inferences), FastAPI, Pydantic, SQLAlchemy, the broker client, the auth provider (OIDC).
- **Expected size.** 12–18 KLOC.
- **Complexity.** `M` — mostly integration and contract discipline; the hard part is a clean job-orchestration facade and streaming.
- **Testing methodology.** Contract tests against the OpenAPI schema; endpoint tests with `httpx.AsyncClient`; authz matrix tests (role × resource); WebSocket integration tests; load tests (Locust/k6); schema-drift detection in CI.

### 2.2 `apps/worker` — Compute Worker Fleet

- **Why it exists.** To execute all long-running, GPU-bound, or otherwise expensive scientific work asynchronously and at scale, isolated from the request path.
- **Problem solved.** Elastic, fault-tolerant execution of training, generation, docking, evaluation, XAI, and ETL jobs with retries, checkpointing, and progress reporting.
- **Public interfaces.** A registry of typed **task handlers** (`train`, `generate`, `dock`, `evaluate`, `explain`, `ingest`, `hpo_trial`, `build_index`); each consumes a validated job spec and emits events + artifacts. Not a network API — invoked via the broker.
- **Dependencies.** All domain packages (`molaris-train`, `-generate`, `-dock`, `-eval`, `-xai`, `-data`, `-hpo`, `-models`, `-chem`), `molaris-core`, `molaris-tracking`, Celery/Ray, CUDA runtime.
- **Expected size.** 8–12 KLOC (thin orchestration over packages; the science lives in packages).
- **Complexity.** `H` — idempotency, checkpoint/resume, GPU lifecycle, backpressure, and graceful cancellation are subtle.
- **Testing methodology.** Task-handler unit tests with fakes; idempotency/retry tests (kill mid-task, assert resume); GPU smoke tests on CI GPU runners; chaos tests (worker eviction); end-to-end pipeline tests on tiny fixtures.

### 2.3 `apps/web` — Web Client (SPA)

- **Why it exists.** A researcher-facing interface to design campaigns, browse candidate molecules, inspect metrics, view XAI explanations, and export reports.
- **Problem solved.** Turns a complex compute platform into an interactive research instrument; makes provenance, uncertainty, and safety caveats visible and unavoidable.
- **Public interfaces.** Human UI only; consumes the `apps/api` contract. Exposes internal typed API-client modules and a component library.
- **Dependencies.** React, TypeScript, TanStack Query, RDKit.js/Ketcher/3Dmol.js/NGL, a charting library, the generated OpenAPI TypeScript client.
- **Expected size.** 20–30 KLOC.
- **Complexity.** `M`–`H` — molecular rendering, large-table virtualization, and real-time run consoles are non-trivial.
- **Testing methodology.** Component tests (Testing Library), visual regression (Playwright + snapshots), E2E user journeys, accessibility (axe) checks, and contract tests against a mocked API generated from the OpenAPI schema.

### 2.4 Infrastructure Modules (`infra/*`) — summarized

| Module | Why / Problem | Interfaces | Size | Complexity | Testing |
|---|---|---|---|---|---|
| `infra/docker` | Reproducible images per service | Dockerfiles, base images | 1–2 KLOC | M | Image build + Trivy scan + smoke run |
| `infra/k8s` | Declarative deploy, autoscaling, GPU scheduling | Helm charts / Kustomize | 3–5 KLOC | H | `helm lint`, kubeconform, ephemeral-cluster e2e |
| `infra/terraform` | Cloud resources (VPC, DB, buckets, node pools) | HCL modules | 3–5 KLOC | H | `terraform validate/plan`, policy (OPA), `terratest` |
| `infra/observability` | Dashboards, alerts, tracing config | Grafana/Prometheus/OTel configs | 1–2 KLOC | M | Alert-rule unit tests (`promtool`), synthetic probes |
| `infra/ci` | Pipelines, runners, caching | GH Actions/GitLab CI YAML | 1–2 KLOC | M | Pipeline dry-runs, `act`, required-check gating |

## 3. Internal Packages

The scientific and platform logic is factored into thirteen versioned Python packages under `packages/`. Each is independently installable (`pip install -e`), independently testable, and depends only on packages *below* it in the layering graph to keep the dependency DAG acyclic.

### 3.0 Package Dependency Graph

```mermaid
flowchart TD
    CORE["molaris-core"]
    CHEM["molaris-chem"]
    DATA["molaris-data"]
    MODELS["molaris-models"]
    TRAIN["molaris-train"]
    EVAL["molaris-eval"]
    GEN["molaris-generate"]
    DOCK["molaris-dock"]
    XAI["molaris-xai"]
    TRACK["molaris-tracking"]
    HPO["molaris-hpo"]
    SERVE["molaris-serving"]
    CLI["molaris-cli"]

    CHEM --> CORE
    DATA --> CORE & CHEM
    MODELS --> CORE & CHEM
    TRACK --> CORE
    TRAIN --> CORE & MODELS & DATA & CHEM & TRACK
    EVAL --> CORE & CHEM & MODELS
    DOCK --> CORE & CHEM
    GEN --> CORE & MODELS & CHEM & EVAL & DOCK & TRACK
    XAI --> CORE & MODELS & CHEM
    HPO --> CORE & TRAIN & EVAL & TRACK
    SERVE --> CORE & MODELS & CHEM
    CLI --> CORE & DATA & TRAIN & GEN & EVAL & DOCK & XAI & HPO & SERVE
```

**Layering rule (enforced in CI via `import-linter`):** `core` depends on nothing internal; `chem`/`data`/`models`/`tracking` form the foundation; `train`/`eval`/`dock` the mid-tier; `generate`/`xai`/`hpo`/`serve` the orchestration tier; `cli` the top. Any cycle fails the build.

---

### 3.1 `molaris-core`

- **Why it exists.** One place for the primitives every other package needs, so cross-cutting concerns are defined once and cannot drift.
- **Problem solved.** Eliminates duplicated config/logging/error/typing code and guarantees consistent domain types (including the uncertainty-bearing `Prediction` type and safety annotations).
- **Public interfaces.**
  - `config`: layered settings loading, `Settings` model, run-snapshot freezing.
  - `logging`: structured logger factory, correlation-ID context.
  - `errors`: typed exception hierarchy (`MolarisError → {ValidationError, ChemistryError, ComputeError, RegistryError, SafetyPolicyError}`).
  - `types`: `SMILES`, `SELFIES`, `MolId`, `Prediction[T]` (value + uncertainty + calibration ref), `Provenance`, `Artifact`, `Seed`.
  - `telemetry`: OpenTelemetry span helpers, metric registry.
- **Dependencies.** Pydantic, structlog, OpenTelemetry SDK. No internal deps.
- **Expected size.** 4–6 KLOC.
- **Complexity.** `L`–`M` (design-sensitive but small).
- **Testing methodology.** Property tests for config merge precedence; exhaustive tests of the exception hierarchy; serialization round-trips for domain types; mutation testing (this code is depended on by everything).

### 3.2 `molaris-chem`

- **Why it exists.** A single, hardened cheminformatics boundary so RDKit/OpenBabel usage is consistent, validated, and safe.
- **Problem solved.** Standardization, validation, descriptor/fingerprint computation, conformer generation, and format conversion — the operations where subtle inconsistency (e.g., tautomer/salt handling) silently corrupts an entire study.
- **Public interfaces.**
  - `standardize(smiles) -> Molecule` (desalt, neutralize, canonical tautomer, canonical SMILES).
  - `validate(smiles) -> ValidationReport` (parse, valence, sanitization).
  - `featurize(mol, spec) -> Features` (ECFP/Morgan, MACCS, RDKit 2D descriptors, graph tensors).
  - `to_selfies` / `from_selfies`; `embed_conformers(mol, n) -> Conformers` (ETKDGv3); `enumerate_stereoisomers`; `murcko_scaffold`; `sa_score`, `qed`, `lipinski`, `pains_filter`, `brenk_filter`.
  - `Molecule` value object (immutable, canonical, hashable → `MolId`).
- **Dependencies.** RDKit, SELFIES, OpenBabel (optional), NumPy; internal: `molaris-core`.
- **Expected size.** 8–12 KLOC.
- **Complexity.** `M`–`H` (chemistry edge cases dominate).
- **Testing methodology.** Golden-file tests against curated reference molecules; property-based tests (round-trip canonicalization idempotence: `std(std(x)) == std(x)`); known-answer tests for descriptors vs. literature values; fuzzing with malformed SMILES; cross-check a descriptor subset against an independent tool.

### 3.3 `molaris-data`

- **Why it exists.** To ingest, clean, deduplicate, split, and version every dataset with full provenance.
- **Problem solved.** Reproducible, leakage-free datasets from heterogeneous sources (ChEMBL, PubChem, BindingDB, PDB, ZINC, internal assays) with scaffold-aware splitting.
- **Public interfaces.**
  - `ingest(source_spec) -> RawDataset`; `curate(RawDataset, pipeline) -> CuratedDataset`.
  - `split(dataset, strategy) -> DatasetSplit` (random / scaffold / temporal / cluster).
  - `Dataset` handle (content-addressed hash, DVC pointer, schema).
  - `deduplicate`, `detect_leakage(train, test)`, `activity_cliff_report`.
  - Loaders that yield framework-ready tensors (PyTorch `Dataset`/`DataLoader` adapters).
- **Dependencies.** Pandas/Polars, PyArrow, DVC, RDKit (via `molaris-chem`), Pydantic; internal: `core`, `chem`.
- **Expected size.** 10–14 KLOC.
- **Complexity.** `H` (data quality and leakage are the top scientific-validity risks).
- **Testing methodology.** Deterministic-split tests (same seed → same partition); leakage assertions (no scaffold crosses train/test); schema-contract tests (Pandera/Great Expectations); regression tests on dataset hashes; synthetic-source fixtures.

### 3.4 `molaris-models`

- **Why it exists.** A catalog of neural architectures and their (de)serialization, decoupled from training loops and orchestration.
- **Problem solved.** Consistent model definitions, weight loading, and a uniform `Model` interface across property predictors and generators.
- **Public interfaces.**
  - Predictors: `DMPNN` (Chemprop-style), `GraphTransformer`, `ChemBERTaClassifier`, `RandomForestQSAR`, `EnsemblePredictor`, `UncertaintyHead` (MC-dropout / deep-ensemble / evidential).
  - Generators: `SmilesRNN`, `SmilesTransformerDecoder`, `JunctionTreeVAE`, `GraphAF`, `EquivariantDiffusionGenerator`, `FragmentReinventPolicy`.
  - Structure/3D: `Pocket2MolHead`, `TargetDiffHead` (interfaces for 3D pocket-conditioned generation).
  - Common: `Model.forward`, `.predict_with_uncertainty`, `.save`, `.load`, `.summary`, `.num_parameters`.
- **Dependencies.** PyTorch, PyTorch Geometric, HuggingFace Transformers, scikit-learn; internal: `core`, `chem`.
- **Expected size.** 18–26 KLOC.
- **Complexity.** `R` (research-grade; architectures evolve).
- **Testing methodology.** Shape/gradient-flow tests (backward pass touches all params); overfit-a-tiny-batch tests (model *can* learn); serialization round-trips; determinism-under-seed tests; numerical-stability tests (no NaN/Inf on edge inputs).

### 3.5 `molaris-train`

- **Why it exists.** To standardize training so every model is trained reproducibly, checkpointed, and tracked identically.
- **Problem solved.** Removes bespoke training scripts; provides mixed precision, gradient accumulation, early stopping, checkpoint/resume, and distributed strategies behind one interface.
- **Public interfaces.** `Trainer.fit(model, datamodule, config) -> TrainResult`; `LightningModule` wrappers per task; callbacks (`EarlyStopping`, `ModelCheckpoint`, `LRMonitor`, `EMA`, `GradientClip`, `TrackingCallback`); `resume(checkpoint)`.
- **Dependencies.** PyTorch Lightning, PyTorch, Ray Train (optional), `molaris-models`, `molaris-data`, `molaris-tracking`, `molaris-core`.
- **Expected size.** 10–14 KLOC.
- **Complexity.** `H`.
- **Testing methodology.** One-step-training determinism; checkpoint→resume equivalence (resumed loss curve matches uninterrupted within tolerance); multi-GPU parity tests (1-GPU vs DDP loss agreement); callback unit tests; smoke train on fixtures in CI.

### 3.6 `molaris-eval`

- **Why it exists.** Trustworthy, standardized evaluation for both predictive models and generative campaigns.
- **Problem solved.** Consistent metrics, calibration assessment, and generative-quality metrics (validity/uniqueness/novelty/diversity/distribution match), so results are comparable across experiments.
- **Public interfaces.**
  - Predictive: `regression_metrics`, `classification_metrics`, `calibration_report` (ECE, reliability), `applicability_domain`.
  - Generative: `validity`, `uniqueness`, `novelty`, `internal_diversity`, `fcd` (Fréchet ChemNet Distance), `kl_divergence_descriptors`, `scaffold_diversity`, `synthesizability_profile`.
  - `Benchmark` runner (e.g., MOSES/GuacaMol-style suites) and `EvaluationReport`.
- **Dependencies.** NumPy/SciPy, scikit-learn, `fcd_torch` (or vendored), `molaris-chem`, `molaris-models`, `molaris-core`.
- **Expected size.** 8–12 KLOC.
- **Complexity.** `M`–`H`.
- **Testing methodology.** Known-answer metric tests (hand-computed small cases); invariance tests (metric under molecule reordering); comparison to reference-suite outputs on public sets; calibration tests on synthetic mis/well-calibrated predictions.

### 3.7 `molaris-generate`

- **Why it exists.** To orchestrate de novo design campaigns: sampling + multi-objective optimization + filtering + ranking.
- **Problem solved.** Turns a raw generator into a *goal-directed* campaign that optimizes a weighted/Pareto objective (potency proxy, QED, SA, ADMET risk, novelty, diversity) under hard constraints (PAINS/Brenk filters, property ranges), with deduplication and lineage.
- **Public interfaces.**
  - `Campaign(spec) -> CampaignResult` (a stream of scored, filtered `CandidateMolecule`s).
  - Optimizers: `ReinforcementOptimizer` (REINVENT-style), `GeneticOptimizer` (graph GA), `BayesianOptimizer` (latent-space BO), `DiffusionSampler`.
  - `ScoringFunction` composition (weighted-sum, Pareto/NSGA-II, constrained), `Filter` chain, `Diversifier` (scaffold/cluster picking).
- **Dependencies.** `molaris-models`, `molaris-eval`, `molaris-dock`, `molaris-chem`, `molaris-tracking`, `molaris-core`; DEAP/pymoo (GA/Pareto), BoTorch (BO).
- **Expected size.** 14–20 KLOC.
- **Complexity.** `R`.
- **Testing methodology.** Objective-improvement tests on toy scoring functions (optimizer provably improves a known landscape); constraint-satisfaction tests (no candidate violates a hard filter); reproducibility under seed; regression on campaign summary statistics.

### 3.8 `molaris-dock`

- **Why it exists.** To estimate structural complementarity between candidates and PDAC-relevant target pockets as one (uncertain) objective among many.
- **Problem solved.** Standardized receptor/ligand preparation and docking/scoring so structure-based signals are reproducible and comparable; explicitly labeled as low-fidelity computational estimates.
- **Public interfaces.** `prepare_receptor(pdb, pocket) -> Receptor`; `prepare_ligand(mol) -> LigandPose`; `dock(receptor, ligand, engine) -> DockingResult` (poses + scores + uncertainty); engine adapters (AutoDock Vina, smina/gnina, DiffDock); `rescore(pose, method)`.
- **Dependencies.** RDKit/OpenBabel, Meeko, AutoDock Vina/gnina binaries, optional DiffDock (Torch); internal: `chem`, `core`.
- **Expected size.** 8–12 KLOC.
- **Complexity.** `H` (external binaries, file formats, nondeterminism).
- **Testing methodology.** Redocking tests (known co-crystal ligand recovered within RMSD tolerance); determinism-with-seed where engines allow; container-pinned engine-version tests; failure-mode tests (malformed receptor handled gracefully).

### 3.9 `molaris-xai`

- **Why it exists.** Chemists must understand *why* a model scored a molecule the way it did; opaque scores are not scientifically actionable.
- **Problem solved.** Attribution over atoms/bonds/substructures and global explanations, mapped back to chemically meaningful features and rendered on molecular depictions.
- **Public interfaces.** `explain(model, mol, method) -> Explanation` (atom/bond attributions, per-feature contributions, counterfactuals); methods: `IntegratedGradients`, `GNNExplainer`, `AttentionRollout`, `SHAP`, `Counterfactual`, `SubstructureAttribution`; `render(explanation) -> figure`.
- **Dependencies.** Captum, SHAP, `molaris-models`, `molaris-chem`, `molaris-core`.
- **Expected size.** 7–10 KLOC.
- **Complexity.** `H`.
- **Testing methodology.** Sanity checks (attribution invariance under input canonicalization; completeness axiom for Integrated Gradients within tolerance); model-randomization test (attributions degrade when weights are randomized); rendering snapshot tests.

### 3.10 `molaris-tracking`

- **Why it exists.** A single abstraction over experiment tracking and artifact/model registries so research is reproducible and comparable, independent of the backend vendor.
- **Problem solved.** Uniform logging of params/metrics/artifacts/lineage; model & dataset registries with stage promotion (`staging → production-research`).
- **Public interfaces.** `Run` context manager (`log_params`, `log_metric`, `log_artifact`, `log_model`, `set_lineage`); `Registry` (`register`, `get`, `promote`, `list`); pluggable backends (`MLflowBackend`, `WandbBackend`, `FileBackend`).
- **Dependencies.** MLflow, optional Weights & Biases, DVC, `molaris-core`.
- **Expected size.** 5–8 KLOC.
- **Complexity.** `M`.
- **Testing methodology.** Backend-contract tests (same behavior across backends via a shared test suite); lineage-graph integrity tests; offline-mode tests (no network → local fallback).

### 3.11 `molaris-hpo`

- **Why it exists.** Systematic, distributed hyperparameter search instead of ad-hoc manual tuning.
- **Problem solved.** Efficient search (TPE/ASHA/PBT/BO) with pruning, parallel trials, and full tracking of the search itself.
- **Public interfaces.** `Study(objective, search_space, strategy) -> StudyResult`; `search_space` DSL; strategies (`OptunaTPE`, `ASHAScheduler`, `PopulationBasedTraining`, `BOHB`); `best_config`, `importance`.
- **Dependencies.** Optuna, Ray Tune, `molaris-train`, `molaris-eval`, `molaris-tracking`, `molaris-core`.
- **Expected size.** 5–8 KLOC.
- **Complexity.** `M`–`H`.
- **Testing methodology.** Convergence on analytic objectives (finds known optimum of a synthetic landscape); pruning-correctness tests; reproducibility-with-seed; distributed-trial fault-tolerance tests.

### 3.12 `molaris-serving`

- **Why it exists.** Low-latency, batched inference for trained models, used by the API for interactive scoring and by workers for batch scoring.
- **Problem solved.** Consistent model loading, warm caches, dynamic batching, and hardware-appropriate execution (ONNX/TensorRT/`torch.compile`), decoupled from training.
- **Public interfaces.** `InferenceService.load(model_ref)`; `predict(batch) -> list[Prediction]`; `predict_with_uncertainty`; `warmup`; adapters (`TorchServeAdapter`, `TritonAdapter`, `InProcessAdapter`).
- **Dependencies.** PyTorch, ONNX Runtime, optional NVIDIA Triton, `molaris-models`, `molaris-chem`, `molaris-core`.
- **Expected size.** 6–9 KLOC.
- **Complexity.** `M`–`H`.
- **Testing methodology.** Parity tests (served output == eager output within tolerance); dynamic-batching correctness; latency/throughput benchmarks in CI (regression gate); cold/warm-start tests.

### 3.13 `molaris-cli`

- **Why it exists.** A scriptable, headless entry point for researchers, CI, and reproducible pipelines.
- **Problem solved.** Everything the UI can trigger, available from a terminal and composable in scripts/notebooks; the canonical way to run reproducible experiments.
- **Public interfaces.** `molaris data ingest|curate|split`, `molaris train`, `molaris eval`, `molaris generate`, `molaris dock`, `molaris explain`, `molaris hpo`, `molaris registry ...`, `molaris report`.
- **Dependencies.** Typer/Click, Rich, all domain packages, `molaris-core`.
- **Expected size.** 4–6 KLOC.
- **Complexity.** `L`–`M`.
- **Testing methodology.** CLI-runner tests (`Typer.CliRunner`), golden-output tests, exit-code contracts, end-to-end smoke pipelines on fixtures.

### 3.14 Package Summary Table

| Package | KLOC | Complexity | Primary risk |
|---|---|---|---|
| molaris-core | 4–6 | L–M | API design lock-in |
| molaris-chem | 8–12 | M–H | Chemistry edge cases |
| molaris-data | 10–14 | H | Data leakage / quality |
| molaris-models | 18–26 | R | Architecture churn |
| molaris-train | 10–14 | H | Distributed correctness |
| molaris-eval | 8–12 | M–H | Metric validity |
| molaris-generate | 14–20 | R | Optimizer stability |
| molaris-dock | 8–12 | H | External-binary fidelity |
| molaris-xai | 7–10 | H | Attribution faithfulness |
| molaris-tracking | 5–8 | M | Backend portability |
| molaris-hpo | 5–8 | M–H | Search efficiency |
| molaris-serving | 6–9 | M–H | Latency/parity |
| molaris-cli | 4–6 | L–M | UX/consistency |
| **Total (packages)** | **~107–157** | | |

---

## 4. Folder Hierarchy

```
molaris/
├── README.md
├── LICENSE
├── pyproject.toml                 # workspace / tooling root (ruff, mypy, pytest, build)
├── uv.lock / poetry.lock          # pinned, hashed lockfile
├── Makefile / justfile            # canonical dev commands
├── .env.example                   # documented, non-secret config template
├── CODEOWNERS
│
├── apps/
│   ├── api/
│   │   ├── src/molaris_api/
│   │   │   ├── main.py            # FastAPI app factory
│   │   │   ├── routers/           # /auth /jobs /molecules /models /datasets /campaigns /reports
│   │   │   ├── schemas/           # Pydantic request/response models
│   │   │   ├── dependencies/      # auth, db session, rate-limit
│   │   │   ├── orchestration/     # job facade → broker
│   │   │   ├── websocket/         # run-progress streaming
│   │   │   └── middleware/        # logging, tracing, error mapping
│   │   ├── tests/
│   │   └── Dockerfile
│   ├── worker/
│   │   ├── src/molaris_worker/
│   │   │   ├── app.py             # Celery/Ray app
│   │   │   ├── handlers/          # train, generate, dock, evaluate, explain, ingest, hpo
│   │   │   ├── lifecycle/         # checkpoint, cancel, heartbeat
│   │   │   └── gpu/               # device manager, memory guard
│   │   ├── tests/
│   │   └── Dockerfile
│   └── web/
│       ├── src/
│       │   ├── app/               # routes, layout
│       │   ├── features/          # campaigns, molecules, training, xai, reports
│       │   ├── components/        # design-system + molecular viewers
│       │   ├── api/               # generated OpenAPI TS client + hooks
│       │   ├── stores/            # client state
│       │   └── lib/               # chem rendering helpers
│       ├── tests/ (unit + e2e)
│       └── Dockerfile
│
├── packages/
│   ├── molaris-core/      src/molaris_core/{config,logging,errors,types,telemetry}/ + tests/
│   ├── molaris-chem/      src/molaris_chem/{standardize,featurize,conformers,filters}/ + tests/
│   ├── molaris-data/      src/molaris_data/{ingest,curate,split,loaders,quality}/ + tests/
│   ├── molaris-models/    src/molaris_models/{predictors,generators,structure,heads}/ + tests/
│   ├── molaris-train/     src/molaris_train/{trainer,modules,callbacks,strategies}/ + tests/
│   ├── molaris-eval/      src/molaris_eval/{predictive,generative,calibration,benchmarks}/ + tests/
│   ├── molaris-generate/  src/molaris_generate/{campaign,optimizers,scoring,filters}/ + tests/
│   ├── molaris-dock/      src/molaris_dock/{prepare,engines,rescore}/ + tests/
│   ├── molaris-xai/       src/molaris_xai/{attribution,counterfactual,render}/ + tests/
│   ├── molaris-tracking/  src/molaris_tracking/{runs,registry,backends}/ + tests/
│   ├── molaris-hpo/       src/molaris_hpo/{study,spaces,strategies}/ + tests/
│   ├── molaris-serving/   src/molaris_serving/{service,adapters,batching}/ + tests/
│   └── molaris-cli/       src/molaris_cli/{commands}/ + tests/
│
├── configs/                       # Hydra config tree (defaults, model/, data/, train/, generate/)
│   ├── config.yaml
│   ├── data/  model/  train/  generate/  dock/  hpo/  logging/  env/
│
├── infra/
│   ├── docker/                    # base images, compose for local dev
│   ├── k8s/                       # Helm charts / Kustomize overlays (dev, staging, prod)
│   ├── terraform/                 # cloud IaC modules
│   ├── observability/             # Grafana dashboards, Prometheus rules, OTel collector
│   └── ci/                        # pipeline definitions, reusable workflows
│
├── data/                          # DVC-tracked pointers only (no raw data in git)
│   ├── raw.dvc  interim.dvc  processed.dvc  external.dvc
│
├── models/                        # registry pointers (no weights in git)
├── notebooks/                     # exploratory; executed & linted in CI (jupytext-paired)
├── scripts/                       # one-off maintenance/migration scripts
├── docs/                          # MkDocs site (architecture, ADRs, API, tutorials, model cards)
│   ├── adr/                       # Architecture Decision Records
│   ├── model_cards/  dataset_cards/
│   └── api/                       # generated reference
└── tests/
    ├── e2e/                       # cross-service journeys
    ├── integration/
    └── fixtures/                  # tiny molecules/datasets/receptors for fast tests
```

**Rationale.** `apps/` are deployables, `packages/` are the reusable science, `configs/` centralizes composable configuration (§18), and *no* large binary artifact (data, weights) lives in git — those are DVC/registry pointers (§10, §15). The `src/` layout prevents accidental imports of un-installed code and matches modern Python packaging.

## 5. Backend Architecture

### 5.1 Style

Hexagonal (ports & adapters) inside each deployable: domain packages expose **ports** (interfaces); infrastructure supplies **adapters** (Postgres, S3, broker, MLflow). This keeps the science testable with in-memory fakes and swaps infrastructure without touching domain logic.

```mermaid
flowchart LR
    subgraph API["apps/api (FastAPI)"]
        R["Routers"] --> S["Application Services"]
        S --> P1[["Port: JobQueue"]]
        S --> P2[["Port: Repository"]]
        S --> P3[["Port: ArtifactStore"]]
    end
    P1 --> A1["Adapter: Celery/Redis"]
    P2 --> A2["Adapter: SQLAlchemy/Postgres"]
    P3 --> A3["Adapter: S3/MinIO"]
    A1 --> BR[("Broker")]
    A2 --> DB[("PostgreSQL")]
    A3 --> OS[("Object Store")]
```

### 5.2 Runtime & Frameworks

- **ASGI** app on **FastAPI** + **Uvicorn** (Gunicorn process manager in prod), fully async I/O.
- **Pydantic v2** for all boundary validation; **SQLAlchemy 2.0 (async)** + **Alembic** for persistence and migrations.
- **Celery** (default) for task distribution with **Redis** broker + result backend; **Ray** for distributed training/HPO/batch inference invoked *from* worker handlers.

### 5.3 Application Service Layer

Thin services coordinate use-cases (e.g., `CampaignService.launch`, `TrainingService.submit`, `MoleculeService.search`). Services own transactions, enforce authorization, translate domain errors to HTTP problems (RFC 9457 `application/problem+json`), and never contain chemistry/ML logic (that lives in packages).

### 5.4 Job State Machine

```mermaid
stateDiagram-v2
    [*] --> QUEUED
    QUEUED --> RUNNING: worker claims (idempotency key)
    RUNNING --> RUNNING: heartbeat + progress events
    RUNNING --> SUCCEEDED: artifacts persisted + lineage written
    RUNNING --> FAILED: exception (retryable?)
    FAILED --> QUEUED: retry (n < max, backoff)
    RUNNING --> CANCELLED: user cancel / preemption
    SUCCEEDED --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
```

Every task is **idempotent** (keyed by `(job_id, attempt)`), **checkpointable** (long jobs persist resumable state), and **observable** (structured events on a per-job channel).

### 5.5 Concurrency & Backpressure

- API stays non-blocking; CPU-bound validation offloaded to a thread pool.
- Broker queues are **priority- and pool-partitioned** (`gpu`, `cpu`, `io`), with per-tenant fair-share and concurrency caps to prevent one campaign from starving others.
- Rate limiting at the edge (token bucket per principal) and admission control on queue depth.

### 5.6 Error Handling & Resilience

Typed exceptions → problem responses; retries with jittered exponential backoff on transient failures only; circuit breakers around external engines (docking binaries, model registry); dead-letter queue for poison tasks; graceful shutdown drains in-flight work.

---

## 6. Frontend Architecture

### 6.1 Stack & Structure

- **React 18 + TypeScript (strict)**, **Vite** build, **TanStack Query** for server-state, lightweight client store (Zustand) for view state, **React Router**.
- **Feature-sliced** organization (`features/campaigns`, `features/molecules`, `features/training`, `features/xai`, `features/reports`), each owning its components, hooks, and API bindings.
- **Generated API client**: the OpenAPI schema produces a typed TS client, so backend/frontend contracts cannot silently drift.

### 6.2 Molecular Visualization Subsystem

| Need | Library | Notes |
|---|---|---|
| 2D structure depiction | **RDKit.js (WASM)** | Canonical, chemistry-accurate rendering; highlights for XAI |
| 2D sketching / editing | **Ketcher** | Researchers draw query/seed structures |
| 3D small-molecule/conformer view | **3Dmol.js** | Lightweight, embeddable |
| 3D protein–ligand complexes | **NGL Viewer** | Docking-pose inspection |

XAI atom/bond attributions are rendered as color overlays on the RDKit.js depiction, keeping explanation and structure visually unified.

### 6.3 Key Screens

1. **Campaign Designer** — pick target/objective/constraints, budget, and generator; preview scoring function.
2. **Run Console** — live progress (WebSocket), metric charts, log tail, cancel.
3. **Candidate Explorer** — virtualized, sortable/filterable table of candidates with 2D depictions, property columns, uncertainty badges, and **mandatory** "computational prediction — not validated" annotations.
4. **Molecule Detail** — 2D/3D views, predicted properties + uncertainty, XAI panel, docking poses, provenance/lineage trail.
5. **Model & Dataset Registry** — cards, metrics, lineage, stage promotion (gated by role).
6. **Report Builder** — assembles an exportable research dossier with automatic caveat sections (§19.7).

### 6.4 Performance & UX

- Table virtualization (TanStack Virtual) for 10⁵-row candidate sets; server-side pagination/sort/filter.
- WASM chemistry work in **Web Workers** to keep the main thread responsive.
- Optimistic UI for cheap mutations; skeleton/suspense loading;全 offline-safe read caching.
- Accessibility: WCAG 2.1 AA target; keyboard-navigable; color-blind-safe palettes (critical for attribution overlays).

---

## 7. Database Schema

### 7.1 Storage Strategy

- **PostgreSQL** is the system of record for **metadata, catalog, and lineage** — *not* for large binaries. Molecular structures are stored canonically (SMILES/InChIKey) with an **RDKit cartridge** column for substructure/similarity SQL queries.
- **Object store (S3/MinIO)** holds datasets, checkpoints, conformers, docking outputs, XAI figures, and reports; PostgreSQL stores their URIs + content hashes.
- **Vector/fingerprint index** (pgvector for ANN over learned embeddings; RDKit cartridge for fingerprint Tanimoto) powers similarity/novelty search.
- **Partitioning**: high-volume tables (`predictions`, `candidate_molecules`, `job_events`) are partitioned by time and/or campaign for prune-friendly queries.

### 7.2 Core Entities (abridged DDL, illustrative)

```sql
-- Identity & tenancy
CREATE TABLE org        (id UUID PK, name TEXT, created_at TIMESTAMPTZ);
CREATE TABLE app_user   (id UUID PK, org_id UUID FK, email CITEXT UNIQUE, role TEXT, created_at TIMESTAMPTZ);
CREATE TABLE project    (id UUID PK, org_id UUID FK, name TEXT, target_gene TEXT, created_by UUID FK);

-- Chemistry
CREATE TABLE molecule (
  id            UUID PRIMARY KEY,
  inchikey      CHAR(27) UNIQUE NOT NULL,          -- canonical identity
  canonical_smiles TEXT NOT NULL,
  rdkit_mol     mol,                                -- RDKit cartridge type
  morgan_fp     bfp,                                -- binary fingerprint (Tanimoto index)
  mw NUMERIC, logp NUMERIC, tpsa NUMERIC, qed NUMERIC, sa_score NUMERIC,
  source        TEXT,                               -- 'chembl','generated',...
  created_at    TIMESTAMPTZ DEFAULT now()
);

-- Datasets & versions (pointers; data in object store + DVC)
CREATE TABLE dataset        (id UUID PK, project_id UUID FK, name TEXT, task TEXT);
CREATE TABLE dataset_version(id UUID PK, dataset_id UUID FK, content_hash TEXT UNIQUE,
                             dvc_path TEXT, n_rows BIGINT, split_strategy TEXT, created_at TIMESTAMPTZ);

-- Targets (PDAC-relevant biology)
CREATE TABLE target (id UUID PK, gene_symbol TEXT, uniprot_id TEXT, pdb_ids TEXT[], notes TEXT);

-- Models & registry
CREATE TABLE model          (id UUID PK, project_id UUID FK, name TEXT, kind TEXT, task TEXT);
CREATE TABLE model_version  (id UUID PK, model_id UUID FK, version TEXT, artifact_uri TEXT,
                             content_hash TEXT, framework TEXT, stage TEXT,      -- staging|production_research|archived
                             training_run_id UUID, created_at TIMESTAMPTZ);

-- Experiment tracking
CREATE TABLE run   (id UUID PK, project_id UUID FK, kind TEXT, git_sha TEXT, config_hash TEXT,
                    seed BIGINT, status TEXT, started_at TIMESTAMPTZ, ended_at TIMESTAMPTZ);
CREATE TABLE run_metric (run_id UUID FK, key TEXT, step INT, value DOUBLE PRECISION, ts TIMESTAMPTZ,
                         PRIMARY KEY (run_id, key, step));
CREATE TABLE run_param  (run_id UUID FK, key TEXT, value JSONB, PRIMARY KEY (run_id, key));
CREATE TABLE artifact   (id UUID PK, run_id UUID FK, uri TEXT, content_hash TEXT, kind TEXT, bytes BIGINT);

-- Jobs (compute plane)
CREATE TABLE job (id UUID PK, project_id UUID FK, kind TEXT, spec JSONB, state TEXT,
                  priority INT, idempotency_key TEXT UNIQUE, submitted_by UUID FK,
                  created_at TIMESTAMPTZ, updated_at TIMESTAMPTZ);
CREATE TABLE job_event (id BIGSERIAL PK, job_id UUID FK, ts TIMESTAMPTZ, level TEXT, kind TEXT, payload JSONB)
  PARTITION BY RANGE (ts);

-- Generation campaigns & candidates
CREATE TABLE campaign (id UUID PK, project_id UUID FK, target_id UUID FK, objective JSONB,
                       constraints JSONB, generator_model_version UUID, run_id UUID FK, created_at TIMESTAMPTZ);
CREATE TABLE candidate_molecule (
  id UUID PK, campaign_id UUID FK, molecule_id UUID FK,
  score DOUBLE PRECISION, objective_breakdown JSONB, rank INT,
  passed_filters BOOLEAN, novelty DOUBLE PRECISION, created_at TIMESTAMPTZ
) PARTITION BY HASH (campaign_id);

-- Predictions (uncertainty is mandatory, not nullable)
CREATE TABLE prediction (
  id UUID PK, molecule_id UUID FK, model_version_id UUID FK, endpoint TEXT,
  value DOUBLE PRECISION NOT NULL,
  uncertainty DOUBLE PRECISION NOT NULL,           -- enforced NOT NULL by design
  in_applicability_domain BOOLEAN NOT NULL,
  created_at TIMESTAMPTZ
) PARTITION BY RANGE (created_at);

-- Docking
CREATE TABLE docking_result (id UUID PK, candidate_id UUID FK, target_id UUID FK, engine TEXT,
                             best_score DOUBLE PRECISION, pose_uri TEXT, rmsd_reference NUMERIC, created_at TIMESTAMPTZ);

-- Explainability
CREATE TABLE explanation (id UUID PK, prediction_id UUID FK, method TEXT, attribution_uri TEXT,
                          figure_uri TEXT, created_at TIMESTAMPTZ);

-- Lineage (generic edge table → full provenance DAG)
CREATE TABLE lineage_edge (from_kind TEXT, from_id UUID, to_kind TEXT, to_id UUID, relation TEXT,
                           PRIMARY KEY (from_kind, from_id, to_kind, to_id, relation));

-- Governance
CREATE TABLE audit_log (id BIGSERIAL PK, actor UUID, action TEXT, resource TEXT, resource_id UUID,
                        ts TIMESTAMPTZ, ip INET, meta JSONB);
```

### 7.3 Indexing & Query Notes

- GiST index on `molecule.rdkit_mol` (substructure) and on `morgan_fp` (Tanimoto similarity via RDKit cartridge).
- `pgvector` HNSW index on learned-embedding columns for semantic/latent similarity.
- Composite indexes on `(campaign_id, rank)`, `(model_version_id, endpoint)`, `(run_id, key, step)`.
- All `content_hash` columns unique → deduplication and content addressing.

### 7.4 Migrations & Data Integrity

Alembic migrations are versioned, reviewed, and run in CI against an ephemeral DB; forward-only in production with expand/contract pattern for zero-downtime changes. Foreign keys, `NOT NULL` on uncertainty, and check constraints (e.g., `score` ranges) enforce invariants at the storage layer.

---

## 8. API Specification

### 8.1 Contract Principles

- **OpenAPI 3.1**, generated from Pydantic models; **`/v1`** URL-versioned; JSON by default.
- Async command endpoints return **`202 Accepted`** + a job resource; results fetched by polling or subscribing.
- Errors use **RFC 9457 `application/problem+json`**. Idempotent creates via `Idempotency-Key` header. Cursor pagination (`?cursor=&limit=`). Cheap ETags on catalog reads.
- **Every prediction payload includes `uncertainty` and an `in_applicability_domain` flag; every candidate/report payload carries the responsible-use disclaimer object** (schema-enforced, §19.7).

### 8.2 Resource Map (representative)

| Method & Path | Purpose | Sync/Async |
|---|---|---|
| `POST /v1/auth/token` | OIDC token exchange | sync |
| `GET /v1/projects` / `POST /v1/projects` | Manage projects | sync |
| `POST /v1/datasets:ingest` | Start ingestion job | async → job |
| `GET /v1/datasets/{id}/versions` | List versioned snapshots | sync |
| `POST /v1/training:submit` | Launch training run | async → job |
| `GET /v1/runs/{id}` / `GET /v1/runs/{id}/metrics` | Run status & curves | sync |
| `POST /v1/hpo:submit` | Launch HPO study | async → job |
| `POST /v1/campaigns` | Launch generation campaign | async → job |
| `GET /v1/campaigns/{id}/candidates` | Paginated candidate list | sync |
| `POST /v1/molecules:predict` | Batch property prediction | sync (small) / async (large) |
| `POST /v1/molecules:search` | Similarity/substructure search | sync |
| `POST /v1/docking:submit` | Dock candidates vs target | async → job |
| `POST /v1/explain` | Generate XAI for a prediction | async → job |
| `GET /v1/models` / `POST /v1/models/{v}:promote` | Registry + stage promotion (RBAC) | sync |
| `POST /v1/reports` | Assemble research dossier | async → job |
| `GET /v1/jobs/{id}` | Job status | sync |
| `WS /v1/jobs/{id}/events` | Live progress stream | streaming |
| `GET /healthz` `GET /readyz` `GET /metrics` | Ops | sync |

### 8.3 Example: Launch a Generation Campaign

**Request** `POST /v1/campaigns`
```json
{
  "project_id": "…",
  "target": {"gene_symbol": "KRAS", "variant": "G12D", "pdb_id": "…"},
  "generator_model_version": "…",
  "objective": {
    "type": "pareto",
    "terms": [
      {"name": "potency_proxy", "model_version": "…", "direction": "maximize", "weight": 1.0},
      {"name": "qed", "direction": "maximize", "weight": 0.5},
      {"name": "sa_score", "direction": "minimize", "weight": 0.5},
      {"name": "admet_risk", "model_version": "…", "direction": "minimize", "weight": 0.5},
      {"name": "novelty", "direction": "maximize", "weight": 0.3}
    ]
  },
  "constraints": {
    "mw_range": [250, 500], "logp_max": 5, "reject_filters": ["PAINS", "Brenk"]
  },
  "budget": {"max_evaluations": 50000, "wall_clock_minutes": 120},
  "seed": 20260709
}
```
**Response** `202 Accepted`
```json
{
  "job_id": "…", "state": "QUEUED",
  "links": {"self": "/v1/jobs/…", "events": "/v1/jobs/…/events", "candidates": "/v1/campaigns/…/candidates"},
  "disclaimer": {
    "intended_use": "computational_hypothesis_generation_only",
    "not_a_medical_device": true,
    "no_clinical_claims": true
  }
}
```

### 8.4 Example: Candidate Payload (note enforced uncertainty & caveat)

```json
{
  "candidate_id": "…", "rank": 7, "canonical_smiles": "…", "inchikey": "…",
  "score": 0.81,
  "objective_breakdown": {"potency_proxy": {"value": 7.9, "uncertainty": 0.6, "in_applicability_domain": true},
                           "qed": 0.72, "sa_score": 3.1, "admet_risk": {"value": 0.22, "uncertainty": 0.08}},
  "novelty": 0.63, "passed_filters": true,
  "provenance": {"campaign_id": "…", "generator_model_version": "…", "run_id": "…", "seed": 20260709},
  "disclaimer": "Computational prediction for research hypothesis generation only; not validated; not clinical advice."
}
```

### 8.5 Versioning & Deprecation

URL-major + header-minor negotiation; deprecations announced via `Sunset`/`Deprecation` headers with ≥ 2 minor-version overlap; contract tests block breaking changes from merging.

## 9. Machine Learning Pipeline

### 9.1 End-to-End View

```mermaid
flowchart LR
    A["Data Sources<br/>ChEMBL·PubChem·BindingDB·PDB·ZINC·internal"] --> B["Ingest & Curate<br/>(molaris-data)"]
    B --> C["Standardize & Featurize<br/>(molaris-chem)"]
    C --> D["Dataset Versioning<br/>(DVC + hash)"]
    D --> E["Train Predictors & Generators<br/>(molaris-train)"]
    E --> F["Evaluate & Calibrate<br/>(molaris-eval)"]
    F --> G{"Meets gates?"}
    G -- no --> H["HPO / iterate<br/>(molaris-hpo)"] --> E
    G -- yes --> I["Register model<br/>(molaris-tracking)"]
    I --> J["Generation Campaign<br/>(molaris-generate)"]
    J --> K["Score · Dock · Filter · Diversify"]
    K --> L["Explain<br/>(molaris-xai)"]
    L --> M["Rank + Report<br/>(uncertainty + caveats)"]
    M --> N["Researcher review → wet-lab (external)"]
```

### 9.2 Model Portfolio

| Task | Models | Uncertainty method |
|---|---|---|
| Property/activity prediction (QSAR) | D-MPNN (Chemprop-style), Graph Transformer, ChemBERTa fine-tune, RF/XGBoost baselines | Deep ensembles, MC-dropout, evidential regression, conformal prediction |
| ADMET & physchem | Multi-task GNN, gradient-boosted baselines | Ensemble + conformal intervals |
| De novo generation (1D/2D) | SMILES RNN/Transformer, SELFIES-VAE, JT-VAE, GraphAF, Graph GA | N/A (generative); downstream scorers carry uncertainty |
| 3D / pocket-conditioned | Equivariant diffusion, Pocket2Mol/TargetDiff-style | Ensemble scoring on generated poses |
| Docking / structure | Vina/gnina, DiffDock | Score variance across seeds/poses |

### 9.3 Golden Rules (enforced)

1. **Split before you touch.** Scaffold/temporal/cluster splits are computed *before* any featurization tuning; the test set is sealed.
2. **No leakage.** `detect_leakage` runs in the training pipeline and fails the job if scaffolds cross splits.
3. **Uncertainty always.** Predictors must expose `predict_with_uncertainty`; the applicability domain is computed and stored.
4. **Determinism.** Global seed, deterministic cuDNN where feasible, captured library/CUDA versions.
5. **Everything tracked.** Data hash, config, git SHA, metrics, artifacts, and lineage recorded per run.

---

## 10. Dataset Pipeline

### 10.1 Stages

```mermaid
flowchart TB
    S1["1. Ingest<br/>connectors per source, schema-validated"] --> S2["2. Normalize<br/>units, activity types (IC50/Ki/Kd → pChEMBL)"]
    S2 --> S3["3. Standardize structures<br/>desalt · neutralize · canonical tautomer · canonical SMILES"]
    S3 --> S4["4. Deduplicate<br/>InChIKey collapse, conflicting-label resolution"]
    S4 --> S5["5. Quality filters<br/>valence, element allowlist, MW/atom-count bounds, PAINS flags"]
    S5 --> S6["6. Label QC<br/>activity-cliff & outlier reports"]
    S6 --> S7["7. Split<br/>scaffold / temporal / cluster; sealed test"]
    S7 --> S8["8. Featurize cache<br/>fingerprints/graph tensors (optional, versioned)"]
    S8 --> S9["9. Version & register<br/>content hash + DVC + dataset card"]
```

### 10.2 Provenance & Versioning

Each dataset version is **content-addressed** (hash of curated rows + config). **DVC** stores the bytes in the object store; PostgreSQL stores the pointer, schema, split strategy, and a **dataset card** (source, license, curation decisions, known biases). Re-running curation with the same inputs/config reproduces the same hash — or the pipeline fails loudly.

### 10.3 Data Quality Gates (CI-enforced on ingestion jobs)

- **Schema contract** (Pandera/Great Expectations): types, ranges, non-null keys.
- **Structural validity ≥ 99.5%** post-standardization; violations quarantined, not dropped silently.
- **Leakage guard**: zero shared Bemis–Murcko scaffolds between train and sealed test.
- **License gate**: sources without a research-compatible license are blocked and logged.
- **Class/assay balance report** attached to the dataset card.

### 10.4 Public: `molaris-data`

`ingest(source_spec) → RawDataset`; `curate(raw, pipeline) → CuratedDataset`; `split(ds, strategy) → DatasetSplit`; `register(ds) → DatasetVersion`; PyTorch loader adapters with on-the-fly or cached featurization.

---

## 11. Model Training Pipeline

### 11.1 Flow

```mermaid
sequenceDiagram
    participant U as Researcher/CLI
    participant API as apps/api
    participant Q as Broker
    participant W as Worker (GPU)
    participant T as molaris-train
    participant TR as molaris-tracking
    U->>API: POST /v1/training:submit (config ref)
    API->>Q: enqueue train task (idempotency key)
    API-->>U: 202 + job_id
    W->>Q: claim task
    W->>TR: start Run (git_sha, config_hash, seed)
    W->>T: Trainer.fit(model, datamodule, cfg)
    loop epochs
        T->>T: forward/backward (AMP, grad-accum)
        T->>TR: log_metric(train/val loss, lr)
        T->>T: checkpoint if improved (EMA)
    end
    T-->>W: TrainResult (best ckpt, metrics)
    W->>TR: log_model + lineage(dataset,version,code)
    W->>API: mark job SUCCEEDED
```

### 11.2 Capabilities

- **PyTorch Lightning** loop: AMP mixed precision, gradient accumulation, gradient clipping, LR schedulers/warmup, EMA, early stopping, deterministic mode.
- **Checkpoint/resume**: atomic checkpoints (weights + optimizer + scheduler + RNG state) → any run resumes bit-comparably.
- **Distributed strategies** (§27): DDP, FSDP, DeepSpeed ZeRO for large models; Ray Train for multi-node orchestration.
- **Reproducibility bundle** written per run: resolved config, `pip freeze`, CUDA/cuDNN versions, dataset hash, seed.

### 11.3 Public: `molaris-train`

`Trainer.fit(model, datamodule, config) → TrainResult`; `resume(checkpoint) → TrainResult`; task `LightningModule`s (`PropertyPredictionModule`, `GenerativePretrainModule`, `RLFinetuneModule`); callback set. Failure modes (OOM, NaN loss, divergence) are detected and reported as typed errors, with OOM triggering an automatic batch-size backoff retry (§28).

---

## 12. Model Evaluation Pipeline

### 12.1 Predictive Evaluation

- **Regression**: RMSE, MAE, R², Spearman; per-scaffold and per-assay breakdowns; **applicability domain** coverage.
- **Classification**: ROC-AUC, PR-AUC, MCC, balanced accuracy; threshold analysis.
- **Calibration**: reliability diagrams, **Expected Calibration Error (ECE)**, and prediction-interval coverage (does a 90% interval contain the truth ~90% of the time?). Miscalibrated models are **blocked from promotion**.

### 12.2 Generative Evaluation

Validity, Uniqueness, Novelty, Internal Diversity, **Fréchet ChemNet Distance (FCD)**, descriptor-distribution KL divergence, scaffold diversity, synthesizability (SA/retro proxy), and **goal-directed** success (fraction of candidates meeting the objective). Benchmarked with MOSES/GuacaMol-style suites for comparability.

### 12.3 Promotion Gates (must pass to register as `production_research`)

```mermaid
flowchart LR
    M["Trained model"] --> G1{"Predictive metrics ≥ thresholds?"}
    G1 -- no --> X["Reject + report"]
    G1 -- yes --> G2{"Calibration ECE ≤ 0.1?"}
    G2 -- no --> X
    G2 -- yes --> G3{"No leakage / AD coverage OK?"}
    G3 -- no --> X
    G3 -- yes --> G4{"Beats current champion?"}
    G4 -- no --> S["Keep as challenger"]
    G4 -- yes --> P["Promote (with model card)"]
```

### 12.4 Uncertainty & Calibration as First-Class Outputs

The `Prediction[value, uncertainty]` type is produced by ensembles/MC-dropout/evidential heads and *post-hoc calibrated* (temperature scaling / conformal prediction). Uncertainty is stored (`NOT NULL`), surfaced in the API/UI, and used by the generation objective (risk-aware ranking). Model cards (§24) record calibration and known failure regions.

---

## 13. Molecule Generation Pipeline

### 13.1 Campaign Architecture

```mermaid
flowchart TB
    SPEC["Campaign spec<br/>target · objective · constraints · budget · seed"] --> GEN["Generator<br/>(RNN/Transformer/VAE/Graph/Diffusion)"]
    GEN --> VAL["Validity + standardize"]
    VAL --> CON{"Hard constraints<br/>PAINS/Brenk, property ranges"}
    CON -- fail --> DROP["Discard (logged)"]
    CON -- pass --> SCORE["Multi-objective scoring<br/>potency proxy · QED · SA · ADMET · (docking)"]
    SCORE --> UNC["Attach uncertainty per objective"]
    UNC --> OPT["Optimizer feedback<br/>RL / GA / Bayesian / diffusion guidance"]
    OPT --> GEN
    SCORE --> DIV["Diversify<br/>scaffold/cluster selection"]
    DIV --> RANK["Pareto/weighted ranking"]
    RANK --> DEDUP["Deduplicate + novelty check vs known chem space"]
    DEDUP --> OUT["Ranked CandidateMolecules + provenance + caveats"]
```

### 13.2 Optimization Strategies

- **Reinforcement learning** (REINVENT-style policy-gradient over a SMILES/graph prior) — strong goal-direction, needs KL-to-prior regularization to preserve validity/diversity.
- **Genetic algorithm** (graph GA, pymoo/DEAP) — robust, model-free, good for multi-objective (NSGA-II Pareto fronts).
- **Bayesian optimization** in a VAE latent space (BoTorch) — sample-efficient when scoring is expensive (e.g., docking).
- **Diffusion sampling** (2D/3D) with property guidance — strong distribution coverage; pocket-conditioned variants for structure-based design.

### 13.3 Scoring Function

Composable `ScoringFunction` = weighted-sum **or** Pareto (NSGA-II) over terms: potency proxy (predicted pActivity + uncertainty penalty), QED, SA score, ADMET risk, docking score (optional), novelty, diversity — subject to hard `Filter`s (structural alerts, property windows, element allowlist). Uncertainty-aware: high-uncertainty predictions are penalized so the campaign does not chase overconfident artifacts.

### 13.4 Outputs & Safeguards

Every candidate carries: canonical structure, per-objective values **with uncertainty**, novelty, filter status, full provenance (generator version, seed, campaign), and the responsible-use disclaimer. The pipeline is explicitly a **hypothesis generator** — no ranking implies efficacy or safety. Generation is scoped to research targets and constrained by structural-alert filters; the platform does not optimize toward toxicity or evasion objectives.

---

## 14. Explainable AI Pipeline

### 14.1 Purpose

A predicted score is only actionable to a medicinal chemist if they can see *which substructures drive it*. XAI converts model outputs into chemically interpretable, uncertainty-aware evidence — and helps catch shortcut learning / dataset artifacts.

### 14.2 Methods & Where They Apply

| Model family | Local attribution | Global / structural |
|---|---|---|
| GNN predictors | GNNExplainer, Integrated Gradients (atom/bond) | Substructure importance, motif mining |
| Transformer (ChemBERTa) | Attention rollout, IG over tokens | Token/fragment importance |
| Tree/RF baselines | SHAP (TreeSHAP) | Global feature importance |
| Any model | **Counterfactuals** ("smallest change that flips the score") | Applicability-domain maps |

### 14.3 Flow

```mermaid
sequenceDiagram
    participant U as User
    participant API as apps/api
    participant W as Worker
    participant X as molaris-xai
    participant C as molaris-chem
    U->>API: POST /v1/explain {prediction_id, method}
    API->>W: enqueue explain task
    W->>X: explain(model, molecule, method)
    X->>C: map attributions → atoms/bonds/scaffold
    X-->>W: Explanation (attributions + counterfactuals)
    W->>C: render overlay on 2D depiction
    W-->>API: figure_uri + structured attributions
    API-->>U: Explanation payload (with faithfulness caveats)
```

### 14.4 Faithfulness & Guardrails

Explanations ship with **sanity checks**: model-randomization test (attributions must change when weights are randomized), input-invariance under canonicalization, and IG completeness within tolerance. Each explanation is labeled with the method's known limitations; XAI is presented as *interpretive evidence*, never as mechanistic proof.

## 15. Experiment Tracking System

### 15.1 Goals

Every experiment must be **reproducible, comparable, and discoverable**. Tracking captures the full 5-tuple that determines a result: **code (git SHA) · config (hash) · data (dataset version hash) · environment (deps + CUDA) · seed**, plus all metrics/artifacts and a lineage DAG.

### 15.2 Design

- **`molaris-tracking`** wraps **MLflow** (default backend) behind a stable interface; **DVC** versions data/artifacts; optional **Weights & Biases** backend for rich dashboards. Vendor lock-in is avoided by the port/adapter boundary.
- A **`Run`** context manager auto-captures git state, resolved config, environment, and seed on entry; logs params/metrics/artifacts during; writes lineage on exit.
- **Registry**: models and datasets have versions and stages (`staging → production_research → archived`); promotion is gated by evaluation results (§12.3) and RBAC.

### 15.3 Lineage

```mermaid
flowchart LR
    DS["DatasetVersion (hash)"] --> RUN["TrainingRun (git_sha, config_hash, seed)"]
    RUN --> MV["ModelVersion (artifact hash)"]
    MV --> CAMP["Campaign"]
    CAMP --> CAND["CandidateMolecule"]
    CAND --> PRED["Prediction (value+uncertainty)"]
    PRED --> EXPL["Explanation"]
    CAND --> REP["Report (with caveats)"]
```

Any artifact resolves its **complete ancestry** through the `lineage_edge` table — a candidate molecule traces back to the exact data, code, and config that produced it. This is the backbone of reproducibility and of the responsible-use audit trail.

---

## 16. Hyperparameter Optimization System

### 16.1 Approach

`molaris-hpo` orchestrates distributed search with **Optuna** (TPE/CMA-ES samplers) and **Ray Tune** (execution, ASHA/PBT schedulers), with **early pruning** to kill unpromising trials cheaply.

| Strategy | When to use |
|---|---|
| **TPE / Bayesian** | Small–medium spaces, expensive evals |
| **ASHA (async successive halving)** | Many cheap trials, aggressive early stopping |
| **PBT** | Jointly evolve schedules/regularization during training |
| **BOHB** | Combine Bayesian model with Hyperband efficiency |

### 16.2 Design & Tracking

- A **search-space DSL** (typed ranges: `float(log)`, `int`, `categorical`, conditional spaces).
- Each trial is a tracked `Run` (child of the study) → the search itself is reproducible; **parameter-importance** and parallel-coordinate analyses are produced.
- **Fault tolerance**: preempted trials resume from checkpoints; the study persists to storage (Optuna RDB) so it survives restarts.
- **Budget control**: max trials, wall-clock, and GPU-hour caps; multi-objective HPO (e.g., accuracy vs. latency) supported via Optuna's NSGA-II.

### 16.3 Flow

```mermaid
flowchart LR
    SP["Search space + objective"] --> ST["Study (Optuna+RayTune)"]
    ST --> T1["Trial 1..N (parallel, pruned)"]
    T1 --> EV["molaris-eval objective"]
    EV --> ST
    ST --> BEST["best_config + importance"]
    BEST --> TR["Register as candidate model config"]
```

---

## 17. Logging Architecture

### 17.1 Principles

- **Structured, JSON logs** (structlog) with a mandatory context set: `timestamp, level, service, env, correlation_id, job_id, run_id, user_id (hashed), git_sha`.
- **Correlation/trace IDs** propagate from the API through the broker into workers → a single request/job is followable end-to-end.
- **Three pillars** unified under **OpenTelemetry**: logs (Loki), metrics (Prometheus), traces (Tempo/Jaeger); exemplars link a metric spike to a trace.

### 17.2 Topology

```mermaid
flowchart LR
    subgraph Services
        API["apps/api"] --> OTEL
        W["apps/worker"] --> OTEL
        WEB["apps/web (RUM)"] --> OTEL
    end
    OTEL["OpenTelemetry Collector"] --> LOKI[("Loki (logs)")]
    OTEL --> PROM[("Prometheus (metrics)")]
    OTEL --> TEMPO[("Tempo (traces)")]
    LOKI & PROM & TEMPO --> GRAF["Grafana (dashboards + alerts)"]
```

### 17.3 Levels, Retention, Privacy

- Levels: `DEBUG` (dev only), `INFO` (lifecycle), `WARNING` (recoverable), `ERROR` (failed op), `CRITICAL` (paging).
- **No secrets or raw PII in logs** — enforced by a redaction processor and CI lint for forbidden patterns; user IDs are hashed.
- Retention tiers: hot 14 days (searchable), warm 90 days (object store), audit logs 1+ year (immutable, WORM). ML metrics live in the tracking store, not the log store.
- **ML-specific logging**: per-epoch metrics, GPU/memory utilization, gradient norms, data-loader throughput, and OOM/NaN events are first-class.

---

## 18. Configuration Management

### 18.1 System

- **Hydra + OmegaConf** compose a hierarchical config tree (`configs/`); **Pydantic Settings** validate and type it; **environment variables** and **secrets** (from the vault, never files in git) override at deploy time.
- **Precedence (low→high):** packaged defaults → config files → env overrides → secret store → CLI/API overrides. Merge order is deterministic and unit-tested.
- **Per-run immutability:** at job start the fully-resolved config is **frozen, hashed, and stored** as an artifact. A run *is* its config hash; nothing mutates it mid-flight.

### 18.2 Config Tree

```
configs/
├── config.yaml            # top-level defaults + defaults list
├── env/{dev,staging,prod}.yaml
├── data/{chembl_kras.yaml, admet_multitask.yaml}
├── model/{dmpnn.yaml, chemberta.yaml, jtvae.yaml, diffusion.yaml}
├── train/{default.yaml, ddp.yaml, fsdp.yaml}
├── generate/{rl_reinvent.yaml, graph_ga.yaml, latent_bo.yaml}
├── dock/{vina.yaml, gnina.yaml}
├── hpo/{asha.yaml, tpe.yaml}
└── logging/{local.yaml, otel.yaml}
```

### 18.3 Rules

- **No magic numbers in code** — all tunables live in config; code reads typed settings objects.
- **Schema-validated**: unknown keys and type mismatches fail fast at load.
- **Secrets are never config values in git**; `.env.example` documents shape only. Config drift between environments is detected by a CI diff check.

## 19. Security Architecture

### 19.1 Threat Model (summary)

Assets: research datasets (some licensed), trained models (IP), generated candidate libraries (IP + responsible-use sensitivity), credentials, compute. Adversaries: external attackers, malicious/compromised insiders, supply-chain compromise, and misuse of generative capability. Approach: **defense in depth + least privilege + zero-trust between services.**

### 19.2 AuthN / AuthZ

- **OIDC** (Keycloak/Auth0/Okta) for human auth → short-lived JWTs; service-to-service via **mTLS** + workload identity.
- **RBAC** (roles: `viewer`, `researcher`, `ml_engineer`, `curator`, `admin`, `auditor`) with **project-scoped** permissions; sensitive actions (model promotion, data export, report publish) require elevated roles and are **audit-logged**.
- Optional **ABAC** for fine-grained rules (e.g., dataset license class gates who may train on it).

### 19.3 Data Protection

- **In transit:** TLS 1.3 everywhere; mTLS inside the mesh. **At rest:** encrypted volumes, bucket SSE, transparent DB encryption.
- **Secrets:** HashiCorp Vault / cloud KMS; short-lived dynamic DB creds; **no secrets in git/images/logs** (scanned in CI with gitleaks/trufflehog).
- **Tenant isolation:** row-level security by `org_id`/`project_id`; separate object-store prefixes; per-tenant broker queues.

### 19.4 Application Security

- Strict input validation (Pydantic) on every boundary; parameterized queries only (no string SQL); output encoding in the SPA; CSP, HSTS, secure cookies, CSRF protection.
- **Sandboxed external engines:** docking binaries and any untrusted parsing run in locked-down containers (read-only FS, dropped capabilities, seccomp, no network) — file-format parsers are a classic RCE surface.
- Rate limiting + WAF at the edge; dependency-confusion protection via private index + hash-pinned lockfile.

### 19.5 Supply-Chain Security

- **Pinned, hash-locked** dependencies; **SBOM** (CycloneDX) generated per build; images scanned (Trivy/Grype); base images minimal (distroless/slim) and pinned by digest.
- **Signed artifacts** (Sigstore/cosign) for images and model checkpoints; provenance attestations (SLSA-aligned). Only signed, scanned images deploy.

### 19.6 Auditing & Monitoring

Immutable audit log (§7) for auth events, data access/export, model promotion, config changes, and report publication; anomaly alerts on unusual export volume or access patterns; regular access reviews.

### 19.7 Responsible-Use & Claims Governance (Normative, product-specific)

This is a **security-relevant functional requirement**, not boilerplate:

1. **Structural claim constraints.** API/report schemas cannot emit "diagnosis", "treatment", "cure", or efficacy/safety assertions; every prediction/candidate/report object carries a machine-readable `intended_use = computational_hypothesis_generation_only` and `not_a_medical_device = true`. Report generation injects a non-removable caveat section.
2. **Uncertainty & applicability domain** are mandatory on every quantitative output (schema `NOT NULL`), preventing overconfident presentation.
3. **Provenance requirement.** No candidate can be exported without complete lineage to data/code/config.
4. **Generation scoping.** Objectives are restricted to research-relevant, benign targets; the platform ships structural-alert filters and does **not** provide objectives that optimize for toxicity, controlled-substance synthesis, or countermeasure evasion. Export of large candidate libraries is rate-limited and audit-logged.
5. **Human-in-the-loop.** Promotion, publication, and export require an authenticated researcher action; the platform never autonomously asserts a scientific conclusion.

---

## 20. Docker Architecture

### 20.1 Image Strategy

- **Multi-stage builds**: a `builder` stage compiles/installs; a minimal `runtime` stage (slim or distroless) ships only what runs. Non-root user, read-only root FS, explicit `HEALTHCHECK`.
- **Layered base images** to maximize cache reuse:
  - `molaris-base-python` (pinned Python + system libs).
  - `molaris-base-chem` (adds RDKit/OpenBabel/docking binaries) — used by worker/dock images.
  - `molaris-base-cuda` (CUDA/cuDNN + PyTorch) — used by GPU worker/training/serving images.
- **Per-deployable images**: `api` (CPU, small), `worker-cpu`, `worker-gpu`, `serving`, `web` (nginx static). Each pinned by digest and signed.

```mermaid
flowchart TB
    PY["molaris-base-python (slim, pinned)"] --> CHEM["molaris-base-chem (RDKit, OpenBabel, Vina/gnina)"]
    PY --> API["api image (CPU)"]
    PY --> WEB["web image (nginx static)"]
    CHEM --> WCPU["worker-cpu image"]
    CUDA["molaris-base-cuda (CUDA+PyTorch)"] --> CHEMG["chem+cuda"]
    CHEM --> CHEMG
    CHEMG --> WGPU["worker-gpu image"]
    CUDA --> SERVE["serving image (Triton/ONNX)"]
```

### 20.2 Build & Reproducibility

Deterministic builds from the hash-pinned lockfile; **BuildKit** cache mounts for wheels; images tagged with git SHA + semver; SBOM + vulnerability scan gate publication. Local dev uses **Docker Compose** (api, worker, redis, postgres, minio, mlflow, grafana) mirroring prod topology.

---

## 21. Deployment Architecture

### 21.1 Target

**Kubernetes** (managed: EKS/GKE/AKS or on-prem for data-residency needs), provisioned by **Terraform**, deployed by **Helm** + **Argo CD** (GitOps).

```mermaid
flowchart TB
    subgraph Edge
        LB["Ingress + WAF + TLS"] 
    end
    subgraph CPU["CPU Node Pool (autoscaled)"]
        API1["api ×N (HPA)"]
        WC["worker-cpu ×M"]
        WEB1["web (static)"]
    end
    subgraph GPU["GPU Node Pool (autoscaled, tainted)"]
        WG["worker-gpu ×K"]
        SRV["serving (GPU)"]
        RAY["Ray head+workers"]
    end
    subgraph Stateful
        PG[("PostgreSQL HA")]
        RDS[("Redis")]
        S3[("Object Store")]
        MLF["MLflow"]
    end
    LB --> API1 & WEB1
    API1 --> RDS --> WC & WG
    WC & WG --> PG & S3 & MLF
    WG --> RAY
    SRV --> S3
```

### 21.2 Environments & Release

- **dev → staging → production-research**, each an isolated namespace/cluster with its own config overlay and data scope.
- **GitOps**: Argo CD reconciles cluster state from git; promotions are pull requests.
- **Progressive delivery**: rolling/blue-green for the API; **canary** for model-serving; automatic rollback on SLO breach.
- **Scaling**: HPA (API on RPS/latency), **KEDA** (workers on queue depth), **Cluster Autoscaler** (GPU nodes scale to zero when idle to control cost).
- **DR**: PITR DB backups, versioned object store, IaC-rebuildable infra; documented RPO/RTO; periodic restore drills.

---

## 22. Testing Strategy

### 22.1 The Pyramid (+ ML-specific layers)

```mermaid
flowchart TB
    U["Unit (fast, hermetic) — majority"] --> I["Integration (DB, broker, engines via testcontainers)"]
    I --> C["Contract (OpenAPI ↔ client; port ↔ adapter)"]
    C --> E["E2E (full user journeys on ephemeral env)"]
    E --> ML["ML validation (data, model, behavioral)"]
    ML --> P["Property / metamorphic + fuzzing"]
```

### 22.2 Standard Testing

- **Unit**: pytest; hermetic; fakes for ports; coverage gate (≥ 85% lines, ≥ 90% on `core`/`chem`).
- **Integration**: **testcontainers** for Postgres/Redis/MinIO; pinned docking-engine containers.
- **Contract**: schema-driven API tests + provider/consumer contracts; import-linter enforces the package DAG.
- **E2E**: Playwright user journeys against an ephemeral stack; smoke pipelines via `molaris-cli`.
- **Performance**: k6/Locust load tests + serving latency regression gates.

### 22.3 ML-Specific Testing (the part generic test plans miss)

- **Data tests**: schema contracts, leakage assertions, distribution/drift checks, deterministic splits.
- **Model tests**: overfit-tiny-batch (capacity), gradient-flow, serialization round-trip, determinism-under-seed, NaN/Inf guards, **serving↔eager parity**.
- **Behavioral/metamorphic tests**: canonicalization invariance (same molecule, different SMILES → same prediction), monotonicity where chemically expected, robustness to trivial perturbations.
- **Evaluation tests**: known-answer metric checks; calibration on synthetic mis/well-calibrated data.
- **XAI tests**: model-randomization and completeness sanity checks.
- **Non-regression**: golden benchmark results tracked; a metric drop beyond tolerance fails CI.

### 22.4 Test Data

Tiny, committed **fixtures** (a handful of molecules, a micro-dataset, one small receptor) make the full pipeline runnable in CI in minutes; large-scale nightly jobs use real datasets on GPU runners.

---

## 23. Continuous Integration Pipeline

### 23.1 Stages

```mermaid
flowchart LR
    A["Commit / PR"] --> B["Lint & format (ruff, black, isort)"]
    B --> C["Type check (mypy strict)"]
    C --> D["Unit tests + coverage"]
    D --> E["Package DAG lint (import-linter)"]
    E --> F["Integration (testcontainers)"]
    F --> G["Security: gitleaks, pip-audit, Trivy, SBOM"]
    G --> H["Build images (BuildKit) + sign (cosign)"]
    H --> I["Contract + E2E on ephemeral env"]
    I --> J["ML smoke (train/gen on fixtures, GPU runner)"]
    J --> K["Docs build + link check"]
    K --> L["Publish artifacts + deploy to staging (Argo CD)"]
```

### 23.2 Policies

- **Required checks** block merge; **trunk-based** development with short-lived branches; **conventional commits** + semantic-release for versioning.
- **Caching**: wheel/uv cache, Docker layer cache, test-result cache → fast feedback (< 10 min for the PR-blocking core).
- **Nightly**: full dataset regeneration, long training smoke, full benchmark suite, dependency-update bot (Renovate) with automated test gating.
- **Reproducibility check**: a scheduled job re-runs a reference training from its recorded config/seed and asserts metrics match within tolerance.
- **GPU runners** are a dedicated, autoscaled CI pool used only for the ML smoke stage to control cost.

## 24. Documentation Strategy

### 24.1 Layers

| Layer | Tool | Audience |
|---|---|---|
| API reference (auto) | mkdocstrings from docstrings; OpenAPI → Redoc | Engineers |
| Architecture & decisions | **MkDocs Material** site + **ADRs** (one file per decision) | Engineers, new hires |
| Tutorials / how-tos | MkDocs + executed notebooks (jupytext) | Researchers |
| **Model cards** | Structured markdown per `model_version` | Researchers, reviewers |
| **Dataset cards** | Structured markdown per `dataset_version` | Researchers, compliance |
| Runbooks / on-call | MkDocs ops section | SRE |

### 24.2 Principles

- **Docs-as-code**: docs live in-repo, reviewed in PRs, built and link-checked in CI; stale docs fail the build.
- **Model & dataset cards are mandatory artifacts**, auto-scaffolded at registration and required (with intended-use, limitations, calibration, biases, and the responsible-use statement) before promotion — this is where scientific integrity and §19.7 governance are documented.
- **ADRs** capture *why* (e.g., "why D-MPNN over a plain GNN", "why Celery + Ray") so future engineers inherit context, not just code.
- Diagrams are Mermaid-in-markdown (version-diffable); a glossary bridges software and chemistry vocabulary.

---

## 25. Performance Optimization Strategy

### 25.1 Principles

Measure first (profilers, flame graphs, `py-spy`, PyTorch profiler, `nsys`), optimize the proven bottleneck, and **gate regressions in CI** with benchmarks. Optimize the *pipeline*, not just the model.

### 25.2 Tactics by Layer

- **Cheminformatics**: vectorized RDKit ops, **cache** standardized structures/fingerprints/conformers (content-addressed), parallelize across CPU cores (joblib/Ray), precompute featurization into columnar (Parquet/Arrow) caches.
- **Data loading**: `num_workers`, pinned memory, prefetch, on-GPU featurization where possible; avoid the dataloader becoming the bottleneck (monitored metric).
- **Training**: mixed precision (AMP/bf16), `torch.compile`, fused optimizers, gradient accumulation, activation checkpointing, efficient attention (FlashAttention) for transformers.
- **Inference/serving**: dynamic batching, ONNX Runtime/TensorRT, `torch.compile`, KV/embedding caches, model warmup; quantization (INT8/FP8) where accuracy permits.
- **API/DB**: async I/O, connection pooling, prepared statements, read replicas, ANN indexes for similarity, pagination, response caching/ETags, N+1 elimination.
- **Object I/O**: multipart/parallel transfers, compression (zstd), and content-addressed dedupe to skip redundant writes.

### 25.3 SLOs (illustrative targets)

- API p95 latency: < 200 ms (catalog reads), < 1 s (small sync predictions).
- Similarity search over 10⁷ molecules: < 500 ms p95.
- Serving throughput: ≥ 10⁴ molecule predictions/s/GPU (batched D-MPNN).
- Campaign of 50k evaluations: < 2 h on one GPU node (target-dependent).

---

## 26. GPU Utilization Strategy

### 26.1 Goals

Keep GPUs **busy and well-fed** (target ≥ 85% SM utilization during training), share them safely, and scale to zero when idle.

### 26.2 Techniques

- **Scheduling**: GPU node pool with taints/tolerations; jobs request GPUs via K8s resource limits; **MIG** partitioning (A100/H100) or **time-slicing** for many small inference jobs; **MPS** for concurrent small kernels.
- **Efficiency**: mixed precision (bf16/fp16 + Tensor Cores), large-enough batches (auto-tuned to memory), `torch.compile`, fused kernels, overlap of compute and H2D/D2H transfers, pinned memory.
- **Utilization monitoring**: DCGM exporter → Prometheus (SM util, memory, power, temperature); alerts on **underutilization** (a GPU at 20% is a bug to fix) and on OOM.
- **Cost control**: cluster autoscaler scales GPU nodes to zero when the queue drains; spot/preemptible GPUs for fault-tolerant training with checkpoint/resume; bin-packing to fill nodes.
- **Right-sizing**: profile whether a workload is compute- or memory-bound and route to the correct GPU class; CPU-only work (docking, ETL) never occupies GPU nodes.

---

## 27. Distributed Training Strategy

### 27.1 Strategy Selection

| Model size | Strategy | Rationale |
|---|---|---|
| Fits on 1 GPU | Single-GPU (AMP + compile) | Simplest; most GNN predictors |
| Fits, want throughput | **DDP** (data parallel) | Near-linear scaling; scaffold-balanced sharding |
| Doesn't fit | **FSDP / DeepSpeed ZeRO-2/3** | Shard params/grads/optimizer state |
| Very large / multi-node | **Ray Train + FSDP/DeepSpeed** | Orchestrated multi-node, elastic |

### 27.2 Design

```mermaid
flowchart TB
    RH["Ray Train head (orchestration, fault tolerance)"] --> W1["Worker GPU 0 (rank 0)"]
    RH --> W2["Worker GPU 1 (rank 1)"]
    RH --> WN["Worker GPU n"]
    W1 <-->|"NCCL all-reduce"| W2
    W2 <-->|"NCCL"| WN
    W1 --> CKPT[("Sharded checkpoints → object store")]
```

- **Communication**: NCCL over NVLink/InfiniBand where available; gradient bucketing and overlap; gradient compression only if network-bound.
- **Data sharding**: distributed, scaffold-aware sampler ensures each rank sees a representative, non-overlapping shard; deterministic per-epoch shuffling by seed.
- **Fault tolerance**: elastic training (Ray/torchrun) tolerates worker loss; frequent sharded checkpoints enable resume; spot-instance preemption is a normal, handled event.
- **Correctness gate**: DDP loss must match single-GPU within tolerance on a fixture (§22.3) — silent distributed bugs are caught in CI.

---

## 28. Memory Management Strategy

### 28.1 GPU Memory

- **Automatic batch-size finder** + **OOM backoff**: on CUDA OOM, the trainer halves the effective batch (with compensating gradient accumulation) and retries, rather than crashing the job.
- **Activation checkpointing** trades compute for memory on deep models; **gradient accumulation** simulates large batches; **ZeRO/FSDP sharding** for optimizer-state-heavy training.
- **Fragmentation control**: `PYTORCH_CUDA_ALLOC_CONF` tuned (expandable segments), explicit cache clearing between phases, avoid retaining computation graphs (`.detach()`/`no_grad` in eval).
- **Leak detection**: memory-growth tests in CI (train N steps, assert steady-state memory), and per-step GPU-memory logging.

### 28.2 Host / Process Memory

- **Streaming datasets**: never load full corpora into RAM; use memory-mapped Arrow/Parquet and iterable datasets; lazy featurization with bounded caches (LRU with size caps).
- **Worker memory guards**: per-task RSS limits; workers recycle after N tasks to bound fragmentation; large intermediate artifacts spill to the object store, not RAM.
- **Backpressure**: dataloader prefetch depth bounded; broker admission control prevents scheduling more concurrent heavy tasks than a node can hold.
- **Object handling**: content-addressed dedupe avoids re-materializing identical artifacts; zero-copy where the framework allows.

---

## 29. Research Workflow

### 29.1 The Loop (from question to reviewed hypothesis)

```mermaid
flowchart LR
    Q["1. Research question<br/>(e.g., novel KRAS-G12D binders)"] --> H["2. Assemble dataset<br/>(curate + version)"]
    H --> M["3. Train + calibrate predictors"]
    M --> V{"4. Pass eval gates?"}
    V -- no --> M
    V -- yes --> G["5. Design generation campaign"]
    G --> S["6. Generate → score → dock → filter → diversify"]
    S --> X["7. Explain top candidates (XAI)"]
    X --> R["8. Researcher review + triage"]
    R --> RP["9. Report (with uncertainty + caveats)"]
    RP --> WL["10. External wet-lab validation"]
    WL -.new data.-> H
```

### 29.2 Roles & Handoffs

- **Curator** owns datasets/cards; **ML engineer** owns models/training/HPO; **computational chemist / researcher** owns campaign design, triage, and interpretation; **reviewer/SAB** signs off on reports.
- Every stage is a tracked, reproducible artifact; the loop is **closed** — wet-lab results feed back as new data (active-learning-ready, §42).

### 29.3 Guardrails in the Workflow

The workflow makes the responsible-use posture concrete: gates block uncalibrated models; every candidate carries uncertainty and provenance; reports auto-include intended-use/limitations; and human sign-off is required before anything leaves the platform. **The output is always a prioritized, explained, uncertainty-quantified list of research hypotheses — never a claim.**

## 30. Data Flow Diagrams

### 30.1 Level-0 (Context)

```mermaid
flowchart LR
    RES(("Researcher")) -->|campaigns, queries| SYS["MOLARIS Platform"]
    SYS -->|candidates, metrics, reports| RES
    EXT["External chem/bio DBs<br/>(ChEMBL, PubChem, PDB…)"] -->|raw data| SYS
    SYS -->|dataset/model artifacts| STORE[("Object Store + Registry")]
    SYS -->|logs/metrics/traces| OBS[("Observability")]
    SYS -->|hypotheses (caveated)| WETLAB(("Wet-lab / SAB (external)"))
```

### 30.2 Level-1 (Major Processes & Stores)

```mermaid
flowchart TB
    subgraph P["Processes"]
        P1["P1 Ingest/Curate"]
        P2["P2 Train/HPO"]
        P3["P3 Evaluate/Calibrate"]
        P4["P4 Generate/Optimize"]
        P5["P5 Dock/Score"]
        P6["P6 Explain"]
        P7["P7 Report"]
    end
    subgraph D["Data Stores"]
        D1[("D1 Dataset store (DVC)")]
        D2[("D2 Model registry")]
        D3[("D3 Molecule/prediction DB")]
        D4[("D4 Run/metric store")]
        D5[("D5 Artifact store")]
    end
    EXT["External DBs"] --> P1 --> D1
    D1 --> P2 --> D2 & D4
    D2 --> P3 --> D4
    D2 --> P4 --> D3 & D5
    P4 --> P5 --> D3
    D3 --> P6 --> D5
    D3 & D5 --> P7 --> D5
```

### 30.3 Generation-Campaign Data Flow (detail)

```mermaid
flowchart LR
    CS["Campaign spec"] --> GENP["Generator"]
    GENP --> RAW["Raw SMILES/graphs"]
    RAW --> STD["Standardize/validate (chem)"]
    STD --> FLT["Filters (PAINS/Brenk/ranges)"]
    FLT --> SC["Scorers (predictors + docking)"]
    SC --> UNC["Uncertainty attach"]
    UNC --> OPT["Optimizer update"]
    OPT --> GENP
    UNC --> DB[("prediction / candidate tables")]
    UNC --> DIVR["Diversify + rank"]
    DIVR --> ART[("candidate library artifact")]
```

---

## 31. UML Diagrams

### 31.1 Component Diagram

```mermaid
flowchart TB
    subgraph Clients
        WEBC["web SPA"]
        CLIC["cli"]
    end
    subgraph API["«service» apps/api"]
        RT["Routers"]
        SVC["Services"]
        ORCH["JobOrchestrator"]
    end
    subgraph WK["«service» apps/worker"]
        HND["Task Handlers"]
    end
    subgraph PKGS["«library» domain packages"]
        direction LR
        core & chem & data & models & train & eval & generate & dock & xai & hpo & tracking & serving
    end
    WEBC & CLIC --> RT --> SVC --> ORCH
    ORCH -->|enqueue| BROKER[("«infra» Broker")]
    BROKER --> HND --> PKGS
    SVC --> serving
    PKGS --> DB[("«infra» Postgres")] & OS[("«infra» Object store")] & REG[("«infra» Registry")]
```

### 31.2 Deployment (UML nodes)

```mermaid
flowchart TB
    subgraph Node_Edge["«node» Ingress"]
        ing["WAF/TLS"]
    end
    subgraph Node_CPU["«node» CPU pool"]
        api["«artifact» api image"]
        wc["«artifact» worker-cpu"]
        web["«artifact» web"]
    end
    subgraph Node_GPU["«node» GPU pool"]
        wg["«artifact» worker-gpu"]
        srv["«artifact» serving"]
    end
    subgraph Node_State["«node» Stateful"]
        pg["«db» PostgreSQL"]
        redis["«db» Redis"]
        minio["«store» S3/MinIO"]
    end
    ing --> api & web
    api --> redis --> wc & wg
    wc & wg --> pg & minio
    srv --> minio
```

### 31.3 Use-Case (research actors)

```mermaid
flowchart LR
    R(("Researcher")) --- UC1(["Design campaign"])
    R --- UC2(["Browse candidates"])
    R --- UC3(["View XAI"])
    R --- UC4(["Export report"])
    ML(("ML Engineer")) --- UC5(["Train model"])
    ML --- UC6(["Run HPO"])
    C(("Curator")) --- UC7(["Curate dataset"])
    A(("Admin")) --- UC8(["Promote model"])
    AU(("Auditor")) --- UC9(["Review audit log"])
```

---

## 32. Sequence Diagrams

### 32.1 Campaign Launch → Results

```mermaid
sequenceDiagram
    actor R as Researcher
    participant API as apps/api
    participant DB as Postgres
    participant Q as Broker
    participant W as worker-gpu
    participant G as molaris-generate
    participant S as molaris-serving
    participant D as molaris-dock
    R->>API: POST /v1/campaigns (spec)
    API->>API: validate + authz + freeze config
    API->>DB: insert job(QUEUED), campaign
    API->>Q: enqueue(generate, idem_key)
    API-->>R: 202 {job_id, links, disclaimer}
    W->>Q: claim task
    W->>G: run Campaign(spec)
    loop optimization budget
        G->>G: sample candidates
        G->>S: predict_with_uncertainty(batch)
        G->>D: dock(top-k) [optional]
        G->>G: score + filter + optimizer update
        W-->>API: progress event (WS)
    end
    G-->>W: ranked candidates + provenance
    W->>DB: persist candidates + predictions
    W->>API: job SUCCEEDED
    R->>API: GET /v1/campaigns/{id}/candidates
    API->>DB: page candidates
    API-->>R: candidates (value+uncertainty+caveat)
```

### 32.2 Training with Resume

```mermaid
sequenceDiagram
    participant W as worker-gpu
    participant T as molaris-train
    participant TR as tracking
    participant OS as Object store
    W->>T: Trainer.fit(...)
    T->>TR: start run (sha, cfg, seed)
    loop epochs
        T->>T: step (AMP, accum)
        T->>OS: checkpoint (weights+opt+rng) if improved
        alt preemption / OOM
            W-->>W: pod evicted / CUDA OOM
            W->>T: resume(last_checkpoint) [or batch-backoff]
            T->>OS: load checkpoint
        end
    end
    T->>TR: log_model + lineage
```

### 32.3 Prediction with Uncertainty (sync)

```mermaid
sequenceDiagram
    actor U as Client
    participant API as apps/api
    participant S as molaris-serving
    participant C as molaris-chem
    U->>API: POST /v1/molecules:predict {smiles[]}
    API->>C: standardize + validate
    C-->>API: canonical mols (invalid → 422)
    API->>S: predict_with_uncertainty(batch)
    S-->>API: [{value, uncertainty, in_AD}]
    API-->>U: predictions + disclaimer
```

---

## 33. Class Diagrams

### 33.1 Core Domain Types (`molaris-core`, `molaris-chem`)

```mermaid
classDiagram
    class Molecule {
        +MolId id
        +str canonical_smiles
        +str inchikey
        +standardize() Molecule
        +featurize(spec) Features
        +scaffold() str
        +__hash__()
    }
    class Prediction~T~ {
        +T value
        +float uncertainty
        +bool in_applicability_domain
        +str model_version_id
        +calibrated() bool
    }
    class Provenance {
        +str git_sha
        +str config_hash
        +int seed
        +str dataset_version
    }
    class Artifact {
        +str uri
        +str content_hash
        +str kind
    }
    class ValidationReport {
        +bool ok
        +list~str~ errors
    }
    Molecule --> ValidationReport : validate()
    Prediction --> Provenance
    Artifact --> Provenance
```

### 33.2 Model Hierarchy (`molaris-models`)

```mermaid
classDiagram
    class Model {
        <<abstract>>
        +forward(x)
        +save(uri)
        +load(uri) Model
        +num_parameters() int
    }
    class Predictor {
        <<abstract>>
        +predict(mols) list~float~
        +predict_with_uncertainty(mols) list~Prediction~
    }
    class Generator {
        <<abstract>>
        +sample(n, cond) list~Molecule~
        +log_prob(mol) float
    }
    Model <|-- Predictor
    Model <|-- Generator
    Predictor <|-- DMPNN
    Predictor <|-- ChemBERTaClassifier
    Predictor <|-- EnsemblePredictor
    Generator <|-- SmilesTransformerDecoder
    Generator <|-- JunctionTreeVAE
    Generator <|-- EquivariantDiffusionGenerator
    class EnsemblePredictor {
        +list~Predictor~ members
        +aggregate() Prediction
    }
```

### 33.3 Generation Orchestration (`molaris-generate`)

```mermaid
classDiagram
    class Campaign {
        +CampaignSpec spec
        +run() CampaignResult
    }
    class Optimizer {
        <<abstract>>
        +propose() list~Molecule~
        +update(scored)
    }
    class ScoringFunction {
        +list~ScoreTerm~ terms
        +Aggregation mode
        +score(mol) ScoreVector
    }
    class Filter {
        <<abstract>>
        +passes(mol) bool
    }
    class Diversifier {
        +select(candidates, k) list
    }
    Campaign --> Optimizer
    Campaign --> ScoringFunction
    Campaign --> Filter
    Campaign --> Diversifier
    Optimizer <|-- ReinforcementOptimizer
    Optimizer <|-- GeneticOptimizer
    Optimizer <|-- BayesianOptimizer
    Optimizer <|-- DiffusionSampler
    Filter <|-- PainsFilter
    Filter <|-- PropertyRangeFilter
```

---

## 34. Entity Relationship Diagrams

### 34.1 Core ERD

```mermaid
erDiagram
    ORG ||--o{ APP_USER : has
    ORG ||--o{ PROJECT : owns
    PROJECT ||--o{ DATASET : contains
    DATASET ||--o{ DATASET_VERSION : versions
    PROJECT ||--o{ MODEL : contains
    MODEL ||--o{ MODEL_VERSION : versions
    DATASET_VERSION ||--o{ RUN : trains
    RUN ||--o{ MODEL_VERSION : produces
    RUN ||--o{ RUN_METRIC : logs
    RUN ||--o{ RUN_PARAM : logs
    RUN ||--o{ ARTIFACT : writes
    PROJECT ||--o{ CAMPAIGN : runs
    TARGET ||--o{ CAMPAIGN : targets
    MODEL_VERSION ||--o{ CAMPAIGN : generates_with
    CAMPAIGN ||--o{ CANDIDATE_MOLECULE : yields
    MOLECULE ||--o{ CANDIDATE_MOLECULE : instance_of
    MOLECULE ||--o{ PREDICTION : has
    MODEL_VERSION ||--o{ PREDICTION : produces
    CANDIDATE_MOLECULE ||--o{ DOCKING_RESULT : docked
    PREDICTION ||--o{ EXPLANATION : explained_by
    APP_USER ||--o{ AUDIT_LOG : acts

    MOLECULE {
        uuid id PK
        char inchikey UK
        text canonical_smiles
        numeric qed
        numeric sa_score
    }
    PREDICTION {
        uuid id PK
        double value
        double uncertainty "NOT NULL"
        bool in_applicability_domain "NOT NULL"
    }
    CANDIDATE_MOLECULE {
        uuid id PK
        double score
        jsonb objective_breakdown
        double novelty
        bool passed_filters
    }
```

### 34.2 Lineage (provenance DAG as edges)

```mermaid
erDiagram
    LINEAGE_EDGE {
        text from_kind PK
        uuid from_id PK
        text to_kind PK
        uuid to_id PK
        text relation PK
    }
    DATASET_VERSION ||--o{ LINEAGE_EDGE : source
    RUN ||--o{ LINEAGE_EDGE : node
    MODEL_VERSION ||--o{ LINEAGE_EDGE : node
    CANDIDATE_MOLECULE ||--o{ LINEAGE_EDGE : node
```

## 35. Technology Stack Justification

Every choice below is justified against alternatives; the criteria are **scientific correctness, reproducibility, ecosystem maturity, team velocity, and operational cost.**

| Layer | Choice | Why (vs. alternatives) |
|---|---|---|
| Core language | **Python 3.11+** | The entire cheminformatics + ML ecosystem (RDKit, PyTorch, DeepChem) is Python-first. Alternatives (Julia, R) have thinner tooling for production ML serving. Performance-critical inner loops offload to C/CUDA libraries. |
| DL framework | **PyTorch** | Dominant in ML research, best support in PyG/HF/Lightning, dynamic graphs suit generative/GNN work. TensorFlow/JAX are viable but the chemistry ecosystem (Chemprop, most generative repos) is PyTorch-centric; JAX considered for future high-throughput needs (§42). |
| Training loop | **PyTorch Lightning** | Removes boilerplate, standardizes distributed/AMP/checkpointing, reduces bugs vs. hand-rolled loops. |
| Graph NN | **PyTorch Geometric** | Mature, optimized message-passing primitives; alternative DGL is comparable but PyG has broader community momentum. |
| Cheminformatics | **RDKit** | The de-facto open standard; correct, battle-tested standardization/descriptors/fingerprints. Nothing else is close in open source. |
| Distributed / HPO exec | **Ray (+ Ray Train/Tune)** | Unifies distributed training, tuning, and batch inference under one scheduler; scales single-node→cluster with minimal code change. |
| HPO search | **Optuna** | Best-in-class samplers/pruners, define-by-run spaces, persistent studies; pairs with Ray Tune for execution. |
| Experiment tracking | **MLflow** | Open, self-hostable, model registry included; W&B optional for richer UI without lock-in (abstracted). |
| Data versioning | **DVC** | Git-native, storage-agnostic large-file versioning → reproducible datasets without bloating git. |
| API framework | **FastAPI** | Async, Pydantic-native validation, automatic OpenAPI; faster to build correct, typed APIs than Flask/Django REST. |
| Validation/typing | **Pydantic v2** | One validation layer for API + config + domain; Rust-core performance. |
| ORM / migrations | **SQLAlchemy 2.0 + Alembic** | Mature async ORM; explicit, reviewable migrations. |
| Database | **PostgreSQL (+ RDKit cartridge + pgvector)** | ACID, JSONB, partitioning, *chemical* substructure/similarity search **in-database**, and ANN vector search — a rare combination that removes a separate chem search service. |
| Task queue | **Celery + Redis** | Simple, proven async task execution for the request→compute boundary; Ray handles the heavy distributed compute it dispatches to. |
| Object storage | **S3 / MinIO** | Standard, cheap, scalable artifact storage; MinIO enables on-prem/air-gapped deployments for data residency. |
| Serving | **NVIDIA Triton / ONNX Runtime** | Dynamic batching + multi-framework + GPU efficiency for production inference; in-process adapter for simple cases. |
| Frontend | **React + TypeScript + Vite** | Largest ecosystem, strong typing end-to-end via generated client, rich molecular-viz libraries. |
| Molecular viz | **RDKit.js, Ketcher, 3Dmol.js, NGL** | Best-in-class, embeddable, chemistry-correct rendering/editing in the browser. |
| Containerization | **Docker + BuildKit** | Reproducible images; universal. |
| Orchestration | **Kubernetes + Helm + Argo CD** | Standard for heterogeneous CPU/GPU scheduling, autoscaling, GitOps. |
| IaC | **Terraform** | Declarative, multi-cloud, mature module ecosystem. |
| Observability | **OpenTelemetry + Prometheus + Grafana + Loki + Tempo** | Vendor-neutral, unified three-pillar observability; DCGM for GPU metrics. |
| Docs | **MkDocs Material + ADRs** | Docs-as-code, searchable, low-friction. |

---

## 36. Third-Party Dependencies

> Each dependency lists **why it is used**. All are pinned and hash-locked; licenses are vetted (research-compatible) as part of the supply-chain gate (§19.5).

### 36.1 Scientific / ML

| Dependency | Purpose / why |
|---|---|
| **rdkit** | Standardization, descriptors, fingerprints, conformers, depiction — the cheminformatics backbone. |
| **selfies** | Robust 100%-valid string representation for generative models (SMILES can be invalid). |
| **openbabel / meeko** | Format conversion and ligand/receptor prep for docking. |
| **torch** | Core deep-learning engine (training + inference). |
| **torch-geometric** | Graph neural network layers for molecular graphs. |
| **pytorch-lightning** | Standardized training loop, distributed, checkpointing. |
| **transformers (HF)** | Chemical language models (ChemBERTa/MolFormer) fine-tuning. |
| **chemprop** | Reference D-MPNN implementation / baseline for property prediction. |
| **deepchem** | Featurizers, splitters, dataset utilities, baseline models. |
| **scikit-learn** | Classical baselines (RF/SVM), metrics, calibration, preprocessing. |
| **xgboost / lightgbm** | Strong gradient-boosted QSAR baselines. |
| **optuna** | Hyperparameter search (samplers + pruners). |
| **ray[train,tune]** | Distributed training, HPO execution, batch inference. |
| **botorch / gpytorch** | Bayesian optimization in latent space for sample-efficient generation. |
| **pymoo / deap** | Multi-objective (NSGA-II) and genetic-algorithm optimizers for generation. |
| **captum** | Attribution methods (Integrated Gradients, etc.) for XAI. |
| **shap** | Model-agnostic / tree explanations. |
| **fcd-torch** | Fréchet ChemNet Distance for generative evaluation. |
| **numpy / scipy** | Numerical foundation. |
| **pandas / polars / pyarrow** | Tabular ETL; Polars/Arrow for large, fast, columnar data. |
| **autodock-vina / gnina (binaries)** | Molecular docking / scoring engines. |

### 36.2 Backend / Platform

| Dependency | Purpose / why |
|---|---|
| **fastapi / uvicorn / gunicorn** | Async API service + production process management. |
| **pydantic / pydantic-settings** | Validation for API, config, and domain types. |
| **sqlalchemy / alembic** | ORM + migrations. |
| **asyncpg / psycopg** | PostgreSQL drivers. |
| **pgvector** | ANN vector similarity in Postgres. |
| **celery / redis** | Async task queue + broker/result backend. |
| **mlflow** | Experiment tracking + model registry. |
| **dvc** | Dataset/artifact versioning. |
| **hydra-core / omegaconf** | Hierarchical config composition. |
| **structlog** | Structured logging. |
| **opentelemetry-sdk** | Tracing/metrics/logs instrumentation. |
| **prometheus-client** | Metrics exposition. |
| **boto3 / minio** | Object-store access. |
| **authlib / python-jose** | OIDC/JWT handling. |
| **typer / rich** | CLI framework + pretty output. |
| **great-expectations / pandera** | Data-quality contracts. |

### 36.3 Frontend

| Dependency | Purpose / why |
|---|---|
| **react / react-dom** | UI framework. |
| **typescript** | End-to-end type safety. |
| **vite** | Fast build/dev server. |
| **@tanstack/react-query** | Server-state caching/sync. |
| **@tanstack/react-virtual** | Virtualized large candidate tables. |
| **zustand** | Lightweight client state. |
| **openapi-typescript / openapi-fetch** | Generated typed API client (contract safety). |
| **@rdkit/rdkit (WASM)** | 2D molecular depiction + highlights. |
| **ketcher** | 2D structure editor. |
| **3dmol / ngl** | 3D molecule / protein–ligand visualization. |
| **visx / echarts / recharts** | Metric and distribution charts. |
| **playwright / @testing-library/react / vitest** | E2E, component, and unit testing. |

### 36.4 Dev / CI / Ops

| Dependency | Purpose / why |
|---|---|
| **pytest (+ -cov, -xdist, hypothesis)** | Testing, coverage, parallelism, property-based tests. |
| **testcontainers** | Real Postgres/Redis/MinIO in integration tests. |
| **ruff / black / isort** | Lint + format (fast, unified). |
| **mypy** | Static typing (strict). |
| **import-linter** | Enforce package dependency DAG. |
| **pre-commit** | Local gate mirroring CI. |
| **uv / poetry** | Deterministic dependency resolution + lockfile. |
| **docker / buildkit** | Image builds. |
| **trivy / grype / gitleaks / pip-audit** | Vulnerability + secret scanning. |
| **cosign / syft (CycloneDX)** | Artifact signing + SBOM. |
| **helm / kustomize / argo-cd / terraform** | Deploy + IaC + GitOps. |
| **mkdocs-material / mkdocstrings** | Documentation site. |
| **renovate** | Automated dependency updates with test gating. |

## 37. Coding Standards

### 37.1 Python

- **Style/format:** `ruff` (lint) + `black` (format) + `isort`; line length 100; enforced in pre-commit and CI.
- **Typing:** full type hints; `mypy --strict` on `packages/` and `apps/`; public APIs fully annotated. `Any` requires justification.
- **Design:** SOLID; ports/adapters at boundaries; pure functions in the science core; dependency injection over globals; no business logic in routers/handlers.
- **Errors:** raise typed `MolarisError` subclasses; never swallow exceptions; no bare `except`. Fail fast at boundaries.
- **Docstrings:** Google style on all public callables, including units and value ranges for chemistry functions (a silent unit bug is a scientific bug).
- **Immutability:** domain value objects are frozen; no mutable global state; configuration is read-only after freeze.
- **Determinism:** seed everything; no wall-clock or randomness in library code without an injected seed/clock.
- **No magic numbers / no secrets in code** (enforced by lint + secret scan).

### 37.2 TypeScript / Frontend

- `eslint` + `prettier`; `strict` TS; no `any`; components typed against the generated API client; hooks-first; accessibility lint (`eslint-plugin-jsx-a11y`).

### 37.3 Repository & Review

- **Trunk-based**, short-lived branches; **conventional commits**; squash-merge with a meaningful message.
- **CODEOWNERS**-gated review; ≥ 1 approval (2 for `core`/`chem`/security/migrations); PRs must pass all required checks and include tests + docs.
- **ADR required** for architecturally significant decisions.
- Definition of Done: code + tests (meeting coverage) + docs + observability (logs/metrics) + passing CI + reviewed.

---

## 38. Project Milestones

| # | Milestone | Key deliverables | Exit criteria | Approx. duration |
|---|---|---|---|---|
| **M0** | Foundations | Monorepo, tooling, CI skeleton, `molaris-core`, config/logging | CI green; `core` at ≥ 90% coverage; ADR process live | 3–4 wks |
| **M1** | Chemistry & Data | `molaris-chem`, `molaris-data`, dataset cards, DVC | Reproducible curated PDAC-target dataset with sealed split; leakage guard passing | 5–7 wks |
| **M2** | Modeling & Training | `molaris-models`, `molaris-train`, `molaris-tracking` | Train+track a calibrated property predictor; resume works; parity tests pass | 6–8 wks |
| **M3** | Evaluation & HPO | `molaris-eval`, `molaris-hpo`, promotion gates | Model card + calibration report; HPO study reproducible; registry promotion gated | 4–6 wks |
| **M4** | Generation & Docking | `molaris-generate`, `molaris-dock` | End-to-end campaign yields ranked, filtered, uncertainty-tagged candidates | 7–9 wks |
| **M5** | XAI & Serving | `molaris-xai`, `molaris-serving` | Faithful, rendered explanations; batched low-latency serving with parity | 5–6 wks |
| **M6** | Platform Surface | `apps/api`, `apps/worker`, `molaris-cli` | Full async job lifecycle; auth/RBAC; audit log; §19.7 governance enforced | 7–9 wks |
| **M7** | Web Client | `apps/web` | Campaign designer, candidate explorer, run console, report builder | 7–9 wks |
| **M8** | Hardening & Launch | Security review, load/perf, DR drill, docs complete | Pen-test passed; SLOs met; runbooks; reproducibility check green | 5–6 wks |

*Durations assume a ~6–9 person cross-functional team; milestones after M2 overlap where dependencies allow.*

---

## 39. Estimated Implementation Order

The order follows the **dependency DAG bottom-up**, delivering a thin end-to-end slice early:

1. **`molaris-core`** — everything depends on it; get config/logging/types/errors right first.
2. **`molaris-chem`** — the correctness boundary; nothing scientific is trustworthy without it.
3. **`molaris-data`** + **`molaris-tracking`** — reproducible datasets and lineage before any modeling.
4. **`molaris-models`** + **`molaris-train`** — a single calibrated predictor, tracked and reproducible (**first vertical slice**).
5. **`molaris-eval`** + **`molaris-hpo`** — trustworthy metrics and gates; tune the predictor.
6. **`molaris-dock`** + **`molaris-generate`** — the scientific payload: end-to-end campaign.
7. **`molaris-xai`** + **`molaris-serving`** — explanations and fast inference.
8. **`apps/worker`** then **`apps/api`** + **`molaris-cli`** — expose the pipelines asynchronously and securely.
9. **`apps/web`** — the researcher interface.
10. **`infra/*`** — matured in parallel throughout; hardened for launch at M8.

**Guiding rule:** prioritize a **walking skeleton** (ingest → train → evaluate → generate → view a candidate, on tiny fixtures) by end of M4, then deepen each stage. Value is de-risked early by proving the full loop before scaling any single component.

---

## 40. Risk Analysis

| # | Risk | Category | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|---|
| R1 | **Data leakage** inflates model metrics → false hypotheses | Scientific | Med | High | Scaffold/temporal splits, automated leakage guard, sealed test, activity-cliff reports | Curator/ML |
| R2 | **Miscalibrated uncertainty** → overconfident candidates | Scientific | Med | High | Calibration gates (ECE), conformal prediction, applicability domain, promotion blocking | ML Lead |
| R3 | **Docking low fidelity** over-trusted | Scientific | High | Med | Label as low-fidelity estimate, ensemble/rescoring, redocking validation, one-of-many objective | Comp-chem |
| R4 | **Generative mode collapse / invalid molecules** | Technical | Med | Med | SELFIES, KL-to-prior regularization, diversity metrics, validity gates | ML |
| R5 | **GPU cost overrun** | Operational | High | Med | Autoscale-to-zero, spot instances + checkpointing, budget caps, utilization alerts | SRE |
| R6 | **Distributed-training correctness bug** (silent) | Technical | Med | High | DDP-vs-single parity gate in CI, deterministic mode, sharded-checkpoint tests | ML Platform |
| R7 | **Reproducibility drift** (env/dep changes) | Technical | Med | High | Hash-locked deps, captured env per run, scheduled reproducibility check | Platform |
| R8 | **Security breach / data exfiltration** | Security | Low | High | Zero-trust, RBAC, encryption, audit log, anomaly alerts, pen-test | Security |
| R9 | **Supply-chain compromise** | Security | Low | High | Pinned+signed deps, SBOM, image scanning, private index | Security |
| R10 | **Misuse / inappropriate claims** (medical/harmful) | Responsible-use | Med | High | §19.7 structural constraints, scoped objectives, structural-alert filters, human sign-off, audit | Product/Security |
| R11 | **External DB license/schema change** | External | Med | Med | Connector abstraction, license gate, cached snapshots, schema-contract tests | Data |
| R12 | **Scope creep / research open-endedness** | Project | High | Med | Walking-skeleton first, milestone gates, ADRs, timeboxed research spikes | Eng Lead |
| R13 | **Key-person dependency** (niche chem/ML expertise) | Project | Med | Med | Pairing, docs/ADRs, model/dataset cards, cross-training | Eng Lead |

Risks are reviewed at each milestone gate; R1, R2, R10 are **standing agenda items** because they bear on scientific validity and responsible use.

---

## 41. Scalability Plan

### 41.1 Dimensions & Approach

| Dimension | Scaling approach |
|---|---|
| **API traffic** | Stateless replicas + HPA; edge caching/ETags; read replicas |
| **Compute throughput** | KEDA-scaled worker pools on queue depth; separate CPU/GPU pools; Ray for burst |
| **Training scale** | DDP → FSDP/ZeRO → multi-node Ray Train; elastic + spot |
| **Data volume** | Columnar (Arrow/Parquet) + streaming datasets; partitioned tables; object store scales horizontally |
| **Molecule catalog / search** | Postgres partitioning + RDKit cartridge; pgvector HNSW; shard by project; offload to a dedicated ANN service if > 10⁸ molecules |
| **Concurrent campaigns** | Per-tenant queues + fair-share scheduling + budget quotas |
| **Team / codebase** | Enforced package DAG, independent testability, CODEOWNERS, contract tests |

### 41.2 Bottleneck Playbook

Ordered by likely first bottleneck: (1) GPU availability → autoscale + spot; (2) data-loader throughput → cached featurization + more workers; (3) similarity search → ANN index tuning/sharding; (4) DB write amplification on predictions → partitioning + batch inserts + async; (5) object-store I/O → multipart + content-addressed dedupe. Each has an owned runbook and a monitored SLO that triggers action before user impact.

### 41.3 Cost Scaling

Scale-to-zero GPU pools, spot for fault-tolerant training, tiered storage (hot/warm/cold), and per-project GPU-hour budgets keep cost proportional to research value, not to peak provisioning.

---

## 42. Future Expansion Plan

| Horizon | Expansion | Rationale |
|---|---|---|
| **Near-term** | **Active-learning loop**: feed wet-lab results back to retrain/refine and propose the next batch | Closes the discovery loop; maximizes information per expensive assay |
| Near-term | **Retrosynthesis / synthesizability** (AiZynthFinder-style) as a first-class objective | Move from "novel" to "novel *and makeable*" |
| Near-term | **Multi-target / selectivity** objectives (on-target vs. anti-targets) | PDAC programs need selectivity, not just potency proxy |
| **Mid-term** | **3D structure-based generative design** at scale (pocket-conditioned diffusion) + free-energy rescoring (FEP-lite) | Higher-fidelity structural signal |
| Mid-term | **Foundation/pretrained chemical models** (self-supervised on 10⁸+ molecules) with parameter-efficient fine-tuning | Better low-data generalization for scarce PDAC assays |
| Mid-term | **Protein-structure integration** (AlphaFold-derived pockets) for targets lacking crystal structures | Expands druggable target space |
| **Long-term** | **Federated / privacy-preserving learning** across institutions | Pool proprietary assay data without sharing raw data |
| Long-term | **Automated experiment design / self-driving lab integration** (propose → external robotic assay → ingest) | End-to-end closed-loop research (still human-gated) |
| Long-term | **JAX/accelerated backends** and inference-optimized deployment for very-high-throughput virtual screening | Throughput/cost at scale |
| Long-term | **Broader oncology targets** beyond PDAC via config-only target onboarding | The architecture is target-agnostic by design |

**All expansions preserve the invariants of this SRS:** reproducibility, mandatory uncertainty, full provenance, human-in-the-loop review, and the responsible-use posture (§19.7). No roadmap item introduces diagnostic, therapeutic, or clinical claims; every advance sharpens *research hypothesis generation*, not medical assertion.

---

## Appendix A — Glossary (software ↔ chemistry bridge)

| Term | Meaning |
|---|---|
| **PDAC** | Pancreatic ductal adenocarcinoma — the research disease context (KRAS-driven in ~90% of cases). |
| **SMILES / SELFIES** | Text encodings of molecules; SELFIES is 100%-valid by construction (better for generation). |
| **InChIKey** | Canonical hashed molecular identifier (used as `molecule` primary identity). |
| **Scaffold (Bemis–Murcko)** | Core ring/linker structure; basis for leakage-safe splits and diversity. |
| **Fingerprint (ECFP/Morgan)** | Bit-vector structural encoding; enables Tanimoto similarity search. |
| **QED / SA score** | Drug-likeness / synthetic-accessibility heuristics (objectives, not verdicts). |
| **ADMET** | Absorption, Distribution, Metabolism, Excretion, Toxicity — predicted, uncertain properties. |
| **D-MPNN** | Directed message-passing neural net; strong molecular property predictor. |
| **Docking** | Estimating a ligand's pose/score in a protein pocket — a *low-fidelity computational estimate*. |
| **FCD** | Fréchet ChemNet Distance — generative-quality metric vs. a reference distribution. |
| **Applicability domain** | The region of chemical space where a model's predictions are trustworthy. |
| **Calibration (ECE)** | Whether predicted confidence matches observed accuracy. |

## Appendix B — Normative Requirements Traceability (selected)

| Req | Statement | Enforced by |
|---|---|---|
| N-1 | No output may assert diagnosis/treatment/cure/efficacy | Schema constraints (§8, §19.7), report generator |
| N-2 | Every quantitative prediction carries uncertainty + AD flag | DB `NOT NULL` (§7), `Prediction` type (§3.1), API (§8) |
| N-3 | Every candidate is fully reproducible from data+code+config+seed | Tracking + lineage (§15), immutable config (§18) |
| N-4 | Invalid molecules never persist | Standardization boundary (§3.2, §10) |
| N-5 | Model promotion requires calibration + no-leakage + card | Promotion gates (§12.3), docs (§24) |
| N-6 | Sensitive actions are authenticated, authorized, and audited | RBAC + audit log (§19) |
| N-7 | Generation objectives are scoped to benign research targets | Campaign constraints + filters (§13.4, §19.7) |

---

## Document End

This specification defines **what** to build and **why**, with enough architectural precision to begin implementation while leaving room for the research-grade components (`molaris-models`, `molaris-generate`) to evolve through experimentation. It is a living document: material changes are made via ADRs and versioned revisions. Implementation should not begin on any research-grade module until its walking-skeleton interface (per §39) is agreed.

*MOLARIS is a computational research instrument for hypothesis generation only — not a medical device, and never a source of diagnostic, therapeutic, or clinical claims.*

