# apps/ — deployables

Three deployable applications compose the `packages/*` science into running
services. All three are **deferred** past the walking skeleton (the `molaris`
CLI is the skeleton's interface); their directories are scaffolded here so the
structure and CODEOWNERS are stable.

- **api/** — FastAPI gateway (REST + WebSocket + GraphQL-read). Stateless entry
  point; never runs GPU/long jobs in-request. *(deferred → M6)*
- **worker/** — Celery/Ray compute-worker fleet running the async task handlers
  (train, generate, dock, evaluate, explain, ingest, hpo). The CLI already calls
  the same package-level functions, so exposing them async later is additive.
  *(deferred → M6)*
- **web/** — React/TypeScript SPA (campaign designer, candidate explorer, run
  console, report builder). *(deferred → M7)*
