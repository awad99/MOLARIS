"""Config-driven model registry (the third pluggability seam).

New architectures — in-tree or shipped as a separate pip package — register a
builder under a name and become selectable **by config alone**
(``ModelRegistry.build(name, cfg)``); nothing in ``train``/``eval``/``generate``/
``cli`` changes. This mirrors a Hydra ``_target_`` but stays dependency-light.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, ClassVar

from molaris_core.errors import RegistryError
from molaris_models.base import Model

__all__ = ["ModelRegistry"]

Builder = Callable[..., Model]


class ModelRegistry:
    """A process-wide registry mapping model names to builder callables."""

    _builders: ClassVar[dict[str, Builder]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Builder], Builder]:
        """Decorator: register ``builder`` under ``name``.

        Raises:
            RegistryError: if ``name`` is already registered (no silent shadowing).
        """

        def decorator(builder: Builder) -> Builder:
            if name in cls._builders:
                raise RegistryError("Model name already registered", context={"name": name})
            cls._builders[name] = builder
            return builder

        return decorator

    @classmethod
    def build(cls, name: str, cfg: Mapping[str, Any] | None = None) -> Model:
        """Instantiate the model registered under ``name`` with ``cfg`` kwargs."""
        if name not in cls._builders:
            raise RegistryError(
                "Unknown model", context={"name": name, "available": cls.available()}
            )
        model = cls._builders[name](**dict(cfg or {}))
        if not isinstance(model, Model):
            raise RegistryError("Builder did not return a Model", context={"name": name})
        return model

    @classmethod
    def available(cls) -> list[str]:
        """Sorted names of all registered models."""
        return sorted(cls._builders)

    @classmethod
    def is_registered(cls, name: str) -> bool:
        return name in cls._builders
