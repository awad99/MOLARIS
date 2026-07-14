# infra/ — infrastructure as code

Scaffolded now; **provisioned later**. The walking skeleton runs locally
(CPU-only, local filesystem + SQLite), so no infrastructure is required to
build or run it. These directories hold the "cloud-ready later" seams:

- **docker/** — reproducible per-service images + local compose.
- **k8s/** — Helm charts / Kustomize overlays (dev, staging, prod); GPU
  scheduling and autoscaling.
- **terraform/** — cloud resources (VPC, DB, buckets, node pools).
- **observability/** — Grafana dashboards, Prometheus rules, OTel collector.
- **ci/** — reusable pipeline definitions.

The application code keeps backend choices swappable (LocalFileStore→S3,
SQLite→Postgres, FileBackend→MLflow, in-process→Celery/Ray, cpu→cuda) so
adopting this infrastructure is configuration, not a rewrite.
