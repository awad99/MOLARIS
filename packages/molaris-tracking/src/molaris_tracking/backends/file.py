"""Local JSON tracking backend with content-addressed artifacts.

Layout under ``root``::

    root/runs/<run_id>.json         one JSON document per run
    root/models/<name>/<version>.json   one document per model version
    root/artifacts/<sha[:2]>/<sha>  content-addressed artifact bytes

Writes are atomic (temp file + replace). This is the offline default; an MLflow
or Postgres backend implements the same :class:`TrackingBackend` contract.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from molaris_core.errors import RegistryError
from molaris_core.storage import ArtifactStore, LocalFileStore
from molaris_tracking.backends.base import TrackingBackend
from molaris_tracking.records import RegisteredModel, RunRecord

__all__ = ["FileBackend"]


class FileBackend(TrackingBackend):
    """A filesystem tracking backend rooted at a directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._runs_dir = self.root / "runs"
        self._models_dir = self.root / "models"
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        self._models_dir.mkdir(parents=True, exist_ok=True)
        self._store = LocalFileStore(self.root / "artifacts")

    @property
    def store(self) -> ArtifactStore:
        return self._store

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)

    # -- runs --------------------------------------------------------------- #
    def save_run(self, record: RunRecord) -> None:
        self._atomic_write(
            self._runs_dir / f"{record.run_id}.json",
            json.dumps(record.to_dict(), indent=2, sort_keys=True),
        )

    def load_run(self, run_id: str) -> RunRecord:
        path = self._runs_dir / f"{run_id}.json"
        if not path.exists():
            raise RegistryError("Run not found", context={"run_id": run_id})
        return RunRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list_runs(self) -> list[RunRecord]:
        records = [
            RunRecord.from_dict(json.loads(p.read_text(encoding="utf-8")))
            for p in self._runs_dir.glob("*.json")
        ]
        return sorted(records, key=lambda r: r.created_at, reverse=True)

    # -- registry ----------------------------------------------------------- #
    def save_model(self, model: RegisteredModel) -> None:
        self._atomic_write(
            self._models_dir / model.name / f"{model.version}.json",
            json.dumps(model.to_dict(), indent=2, sort_keys=True),
        )

    def models_named(self, name: str) -> list[RegisteredModel]:
        directory = self._models_dir / name
        if not directory.exists():
            return []
        models = [
            RegisteredModel.from_dict(json.loads(p.read_text(encoding="utf-8")))
            for p in directory.glob("*.json")
        ]
        return sorted(models, key=lambda m: m.version)

    def list_models(self) -> list[RegisteredModel]:
        models: list[RegisteredModel] = []
        for directory in sorted(self._models_dir.glob("*")):
            if directory.is_dir():
                models.extend(self.models_named(directory.name))
        return models

    def _new_run_id(self) -> str:
        return uuid.uuid4().hex
