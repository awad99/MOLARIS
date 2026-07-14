"""molaris-core — foundational primitives shared by every MOLARIS package.

Config, structured logging, a typed error hierarchy, uncertainty-bearing domain
types, telemetry, content-addressed storage, and device resolution — defined
once, depended on by all, and enforced to have no internal dependencies.
"""

from __future__ import annotations

from molaris_core.config import Environment, RunSnapshot, Settings, load_settings
from molaris_core.device import Device, resolve_device
from molaris_core.errors import (
    ChemistryError,
    ComputeError,
    MolarisError,
    RegistryError,
    SafetyPolicyError,
    ValidationError,
)
from molaris_core.logging import (
    bind_correlation_id,
    clear_correlation_id,
    configure_logging,
    get_correlation_id,
    get_logger,
)
from molaris_core.storage import ArtifactStore, LocalFileStore, build_store
from molaris_core.telemetry import configure_telemetry, get_tracer, span
from molaris_core.types import (
    SELFIES,
    SMILES,
    UNCALIBRATED,
    Artifact,
    MolId,
    Prediction,
    Provenance,
    Seed,
)

__version__ = "0.1.0"

__all__ = [
    "SELFIES",
    "SMILES",
    "UNCALIBRATED",
    "Artifact",
    "ArtifactStore",
    "ChemistryError",
    "ComputeError",
    "Device",
    "Environment",
    "LocalFileStore",
    "MolId",
    "MolarisError",
    "Prediction",
    "Provenance",
    "RegistryError",
    "RunSnapshot",
    "SafetyPolicyError",
    "Seed",
    "Settings",
    "ValidationError",
    "__version__",
    "bind_correlation_id",
    "build_store",
    "clear_correlation_id",
    "configure_logging",
    "configure_telemetry",
    "get_correlation_id",
    "get_logger",
    "get_tracer",
    "load_settings",
    "resolve_device",
    "span",
]
