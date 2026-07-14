"""The ``Run`` context manager (reproducibility + lineage, N-3).

Opening a run captures a frozen config snapshot; within the block, callers log
params, metrics, and content-addressed artifacts and declare input lineage. On a
clean exit the run is marked ``completed``; on an exception it is marked
``failed`` and the exception propagates. Everything is delegated to a
:class:`TrackingBackend`, so a run is identical across backends.
"""

from __future__ import annotations

import uuid
from types import TracebackType
from typing import Any

from molaris_core.config import RunSnapshot
from molaris_core.types import Artifact
from molaris_tracking.backends.base import TrackingBackend
from molaris_tracking.records import RunRecord

__all__ = ["Run", "start_run"]


class Run:
    """An open, mutating handle to a tracked run.

    Use as a context manager (preferred) so status is finalized automatically.
    """

    def __init__(self, backend: TrackingBackend, record: RunRecord) -> None:
        self._backend = backend
        self._record = record

    @property
    def run_id(self) -> str:
        return self._record.run_id

    @property
    def record(self) -> RunRecord:
        return self._record

    def _flush(self) -> None:
        self._backend.save_run(self._record)

    def log_params(self, params: dict[str, Any]) -> None:
        """Merge params into the run (JSON-safe values)."""
        self._record.params.update(params)
        self._flush()

    def log_metric(self, key: str, value: float) -> None:
        """Record a scalar metric (last write wins)."""
        self._record.metrics[key] = float(value)
        self._flush()

    def log_metrics(self, metrics: dict[str, float]) -> None:
        for key, value in metrics.items():
            self._record.metrics[key] = float(value)
        self._flush()

    def log_bytes(
        self, data: bytes, *, name: str, media_type: str = "application/octet-stream"
    ) -> Artifact:
        """Store bytes in the content-addressed store and attach as ``name``."""
        artifact = self._backend.store.put_bytes(data, media_type=media_type)
        self._record.artifacts[name] = artifact.sha256
        self._flush()
        return artifact

    def set_lineage(self, inputs: list[str]) -> None:
        """Declare the input content hashes this run consumed."""
        self._record.lineage = list(inputs)
        self._flush()

    def finish(self, status: str = "completed") -> None:
        from molaris_core.types import utc_now_iso

        self._record.status = status  # type: ignore[assignment]
        self._record.finished_at = utc_now_iso()
        self._flush()

    def __enter__(self) -> Run:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.finish("failed" if exc_type is not None else "completed")


def start_run(
    backend: TrackingBackend,
    *,
    name: str,
    snapshot: RunSnapshot | None = None,
    run_id: str | None = None,
) -> Run:
    """Create and persist a new ``running`` run, returning its :class:`Run`."""
    record = RunRecord(
        run_id=run_id or uuid.uuid4().hex,
        name=name,
        status="running",
        snapshot=snapshot.to_dict() if snapshot is not None else None,
    )
    backend.save_run(record)
    return Run(backend, record)
