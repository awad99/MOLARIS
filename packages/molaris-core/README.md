# molaris-core

The foundational package every other MOLARIS package depends on. It has **no
internal dependencies** (enforced in CI). It defines cross-cutting primitives
once, so they cannot drift:

- **`errors`** — typed exception hierarchy (`MolarisError` → `ValidationError`,
  `ChemistryError`, `ComputeError`, `RegistryError`, `SafetyPolicyError`).
- **`config`** — layered `Settings` (defaults < YAML file < env < overrides) and
  immutable, content-addressed `RunSnapshot` freezing (reproducibility, N-3).
- **`logging`** — structured `structlog` logger factory with correlation-ID
  context.
- **`types`** — domain value objects: `SMILES`, `SELFIES`, `MolId`, `Seed`,
  `Prediction[T]` (uncertainty is structurally mandatory, N-2), `Provenance`,
  `Artifact`.
- **`telemetry`** — thin OpenTelemetry span/tracer helpers (no-op locally).
- **`storage`** — `ArtifactStore` ABC + content-addressed `LocalFileStore`, with
  a `build_store(uri)` factory (S3 is a documented seam).
- **`device`** — `resolve_device()` with no hard dependency on torch.
