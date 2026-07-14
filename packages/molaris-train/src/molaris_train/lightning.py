"""PyTorch Lightning adapter — the TPU/GPU training path for token models.

This is the *scale-out* counterpart to the hand-rolled CPU :class:`Trainer`. It
wraps a token-transformer's underlying ``nn.Module`` in a ``LightningModule`` and
lets Lightning own device placement, so the **same model object** trains on CPU
here and across all 8 cores of a TPU v4 on Colab (``accelerator="tpu",
devices=8``) via Lightning's ``XLAStrategy`` — with bf16 mixed precision, gradient
accumulation, gradient checkpointing (on the model), efficient dataloading, and a
distributed sampler, all handled by Lightning.

``lightning`` and ``torch_xla`` are imported lazily so importing ``molaris_train``
never requires them; only calling :func:`fit_lightning` does.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from molaris_core.errors import ComputeError
from molaris_data import DatasetSplit
from molaris_models import SmilesTransformer, Task
from molaris_models.featurizers.token import TokenFeaturizer

__all__ = [
    "LightningResult",
    "LightningTrainConfig",
    "TokenDataset",
    "fit_lightning",
    "resolve_accelerator",
]


@dataclass(frozen=True, slots=True)
class LightningTrainConfig:
    """Hyperparameters for the Lightning training path."""

    epochs: int = 10
    lr: float = 3e-4
    batch_size: int = 256
    weight_decay: float = 0.01
    seed: int = 0
    accelerator: str = "auto"  # "auto" | "cpu" | "gpu" | "tpu"
    devices: str | int = "auto"
    precision: str = "32-true"  # e.g. "bf16-mixed" on TPU
    accumulate_grad_batches: int = 1
    gradient_clip_val: float = 0.0
    num_workers: int = 0
    use_scheduler: bool = True  # linear warmup + cosine decay (practical for transformers)
    warmup_ratio: float = 0.1


@dataclass(slots=True)
class LightningResult:
    """Outcome of a Lightning run."""

    model: SmilesTransformer
    epochs: int
    train_loss: float
    val_loss: float | None
    accelerator: str
    devices: str | int


def resolve_accelerator(preference: str = "auto") -> tuple[str, str | int]:
    """Resolve (accelerator, devices) — automatic CPU/GPU/TPU selection.

    ``"auto"`` prefers TPU (if ``torch_xla`` is importable), then CUDA GPU, then
    CPU. Explicit preferences are honored.
    """
    pref = (preference or "auto").lower()
    if pref == "tpu":
        return "tpu", 8
    if pref == "gpu":
        return "gpu", 1
    if pref == "cpu":
        return "cpu", 1
    # auto-detect
    try:  # pragma: no cover - TPU only exists on Colab/GCP
        import torch_xla  # noqa: F401

        return "tpu", 8
    except Exception:
        pass
    if torch.cuda.is_available():  # pragma: no cover - no GPU in CI
        return "gpu", 1
    return "cpu", 1


class TokenDataset(TorchDataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """A torch ``Dataset`` yielding fixed-length ``(input_ids, mask, target)``.

    Fixed padding (from the featurizer's ``max_len``) keeps tensor shapes static —
    important so XLA does not recompile for every batch on TPU.
    """

    def __init__(
        self, molecules: Sequence[Any], targets: Sequence[float], featurizer: TokenFeaturizer
    ) -> None:
        self._encoded = [featurizer.encode(str(m.canonical_smiles)) for m in molecules]
        self._targets = [float(t) for t in targets]
        self._featurizer = featurizer

    def __len__(self) -> int:
        return len(self._encoded)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = self._featurizer.collate([self._encoded[index]])
        return (
            batch.input_ids[0],
            batch.attention_mask[0],
            torch.tensor(self._targets[index], dtype=torch.float32),
        )


def _build_lit_module(net: nn.Module, task: Task, config: LightningTrainConfig) -> Any:
    import lightning.pytorch as pl

    loss_fn: nn.Module = nn.BCEWithLogitsLoss() if task == Task.CLASSIFICATION else nn.MSELoss()

    class MolarisLitModule(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.net = net
            self.loss_fn = loss_fn

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.net(input_ids, attention_mask)

        def training_step(self, batch: Any, _batch_idx: int) -> torch.Tensor:
            input_ids, attention_mask, target = batch
            out = self(input_ids, attention_mask)
            loss = self.loss_fn(out, target)
            self.log("train_loss", loss, prog_bar=True, sync_dist=True)
            return loss

        def validation_step(self, batch: Any, _batch_idx: int) -> None:
            input_ids, attention_mask, target = batch
            out = self(input_ids, attention_mask)
            self.log("val_loss", self.loss_fn(out, target), prog_bar=True, sync_dist=True)

        def configure_optimizers(self) -> Any:
            optimizer = torch.optim.AdamW(
                self.net.parameters(), lr=config.lr, weight_decay=config.weight_decay
            )
            if not config.use_scheduler:
                return optimizer
            # Linear warmup + cosine decay over the full training horizon.
            from transformers import get_cosine_schedule_with_warmup

            total_steps = max(1, int(self.trainer.estimated_stepping_batches))
            warmup_steps = int(config.warmup_ratio * total_steps)
            scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
            }

    return MolarisLitModule()


def fit_lightning(
    model: SmilesTransformer, split: DatasetSplit, config: LightningTrainConfig | None = None
) -> LightningResult:
    """Train a :class:`SmilesTransformer` with Lightning (CPU/GPU/TPU).

    The transformer's underlying module is trained in place, then moved back to
    CPU so downstream evaluation/generation runs on host as usual.
    """
    import lightning.pytorch as pl

    if not isinstance(model, SmilesTransformer):
        raise ComputeError(
            "fit_lightning currently supports SmilesTransformer backends",
            context={"model": type(model).__name__},
        )
    cfg = config or LightningTrainConfig()
    pl.seed_everything(cfg.seed, workers=True)

    featurizer = model.featurizer
    train_ds = TokenDataset(split.train.molecules, split.train.targets, featurizer)
    val_ds = TokenDataset(split.test.molecules, split.test.targets, featurizer)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )

    accelerator, devices = resolve_accelerator(cfg.accelerator)
    if cfg.devices != "auto":
        devices = cfg.devices

    lit = _build_lit_module(model.module, model.metadata.task, cfg)
    trainer = pl.Trainer(
        max_epochs=cfg.epochs,
        accelerator=accelerator,
        devices=devices,
        precision=cfg.precision,
        accumulate_grad_batches=cfg.accumulate_grad_batches,
        gradient_clip_val=cfg.gradient_clip_val or None,
        deterministic=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(lit, train_loader, val_loader)

    # Bring weights back to host for CPU eval/generate/serialization.
    model.module.to("cpu")
    model.set_train_mode(False)

    metrics = trainer.callback_metrics
    train_loss = float(metrics.get("train_loss", torch.tensor(float("nan"))))
    val_metric = metrics.get("val_loss")
    val_loss = float(val_metric) if val_metric is not None else None
    return LightningResult(
        model=model,
        epochs=cfg.epochs,
        train_loss=train_loss,
        val_loss=val_loss,
        accelerator=accelerator,
        devices=devices,
    )
