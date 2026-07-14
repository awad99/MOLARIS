"""Layered application settings.

Precedence (lowest → highest):

    field defaults  <  YAML config file  <  environment (MOLARIS_*)  <  explicit overrides

:func:`load_settings` resolves these layers deterministically. The resolution is
intentionally explicit (a merged dict passed as constructor kwargs) rather than
relying on implicit source ordering, so precedence is easy to reason about and
property-test.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ValidationError as PydanticValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from molaris_core.errors import ValidationError

__all__ = ["Environment", "Settings", "load_settings"]

_ENV_PREFIX = "MOLARIS_"


class Environment(StrEnum):
    DEV = "dev"
    STAGING = "staging"
    PROD = "prod"


class Settings(BaseSettings):
    """Resolved MOLARIS configuration.

    Field defaults are the lowest-precedence layer. Prefer :func:`load_settings`
    over constructing this directly, so file/env/override layering is applied.
    """

    model_config = SettingsConfigDict(
        env_prefix=_ENV_PREFIX,
        extra="ignore",
        frozen=True,
        validate_default=True,
    )

    environment: Environment = Environment.DEV
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 0

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = False

    data_dir: Path = Path("data")
    artifact_store_uri: str = "file://./artifacts"
    tracking_backend: Literal["file", "mlflow", "wandb"] = "file"
    telemetry_enabled: bool = False


def _read_yaml(config_file: str | Path) -> dict[str, Any]:
    path = Path(config_file)
    if not path.exists():
        raise ValidationError("Config file not found", context={"path": str(path)})
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValidationError(
            "Config file must contain a mapping at the top level",
            context={"path": str(path), "type": type(data).__name__},
        )
    return dict(data)


def _env_overlay() -> dict[str, Any]:
    """Collect ``MOLARIS_<FIELD>`` environment variables as a field->value dict."""
    overlay: dict[str, Any] = {}
    for name in Settings.model_fields:
        env_key = f"{_ENV_PREFIX}{name.upper()}"
        if env_key in os.environ:
            overlay[name] = os.environ[env_key]
    return overlay


def load_settings(
    *,
    config_file: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Settings:
    """Resolve :class:`Settings` from all layers.

    Args:
        config_file: optional YAML file (the file layer). Missing file raises.
        overrides: optional highest-precedence values (e.g. CLI flags).

    Raises:
        ValidationError: if the file is malformed or the resolved values are
            invalid.
    """
    merged: dict[str, Any] = {}
    if config_file is not None:
        merged.update(_read_yaml(config_file))
    merged.update(_env_overlay())
    if overrides:
        merged.update(dict(overrides))

    try:
        return Settings(**merged)
    except PydanticValidationError as exc:
        raise ValidationError(
            "Invalid settings", context={"errors": exc.errors(include_url=False)}
        ) from exc
