"""SmilesTransformer — a TPU-oriented token-transformer backend (HF Transformers).

A small BERT-style encoder over SMILES tokens with masked-mean pooling and a
regression/classification head. Uncertainty is structural via **MC-dropout**
(N-2): several stochastic forward passes give a predictive mean and spread — no
bare-scalar path. Supports **gradient checkpointing** for memory-lean training of
larger configs. It is a plain ``GradientTrainable`` ``Model``: the existing
Trainer trains it on CPU/GPU unchanged, and the Lightning adapter trains it on
TPU — same object, same featurizer seam.

``transformers`` is imported lazily so ``import molaris_models`` stays fast.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn

from molaris_core.errors import ComputeError
from molaris_core.types import UNCALIBRATED, Prediction
from molaris_models.base import Family, Model, ModelMetadata, Task, TrainingKind
from molaris_models.featurizers.base import Batch
from molaris_models.featurizers.token import TokenBatch, TokenFeaturizer
from molaris_models.registry import ModelRegistry

__all__ = ["SmilesTransformer"]


class _TransformerNet(nn.Module):
    """Encoder + masked-mean pooling + linear head (one trainable module)."""

    def __init__(
        self,
        *,
        vocab_size: int,
        max_len: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        ff_dim: int,
        dropout: float,
        pad_id: int,
        gradient_checkpointing: bool,
    ) -> None:
        super().__init__()
        from transformers import BertConfig, BertModel

        config = BertConfig(
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            intermediate_size=ff_dim,
            max_position_embeddings=max_len,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            pad_token_id=pad_id,
            type_vocab_size=1,
        )
        self.encoder = BertModel(config, add_pooling_layer=False)
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = output.last_hidden_state  # (N, L, d)
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(self.dropout(pooled)).squeeze(-1)


class SmilesTransformer(Model):
    """A SMILES-token transformer predictor with MC-dropout uncertainty."""

    def __init__(
        self,
        *,
        task: Task = Task.REGRESSION,
        max_len: int = 128,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 2,
        ff_dim: int | None = None,
        dropout: float = 0.1,
        mc_dropout_samples: int = 8,
        gradient_checkpointing: bool = False,
        seed: int = 0,
        name: str = "smiles-transformer",
    ) -> None:
        if task not in (Task.REGRESSION, Task.CLASSIFICATION):
            raise ComputeError(
                "SmilesTransformer supports regression/classification only",
                context={"task": str(task)},
            )
        if d_model % n_heads != 0:
            raise ComputeError(
                "d_model must be divisible by n_heads",
                context={"d_model": d_model, "n_heads": n_heads},
            )
        self._task = Task(task)
        self._max_len = max_len
        self._d_model = d_model
        self._n_layers = n_layers
        self._n_heads = n_heads
        self._ff_dim = ff_dim or 4 * d_model
        self._dropout = dropout
        self._mc_samples = max(1, mc_dropout_samples)
        self._gradient_checkpointing = gradient_checkpointing
        self._seed = seed
        self._name = name
        self._featurizer = TokenFeaturizer(max_len=max_len)

        torch.manual_seed(seed)  # deterministic weight init
        self._net = _TransformerNet(
            vocab_size=self._featurizer.vocab_size,
            max_len=max_len,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            ff_dim=self._ff_dim,
            dropout=dropout,
            pad_id=self._featurizer.pad_id,
            gradient_checkpointing=gradient_checkpointing,
        )
        self._net.eval()

    # -- Model contract ----------------------------------------------------- #
    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name=self._name,
            task=self._task,
            family=Family.PREDICTOR,
            training_kind=TrainingKind.GRADIENT,
            featurizer_key=self._featurizer.spec_key,
            extra={
                "d_model": self._d_model,
                "n_layers": self._n_layers,
                "gradient_checkpointing": self._gradient_checkpointing,
            },
        )

    @property
    def featurizer(self) -> TokenFeaturizer:
        return self._featurizer

    @property
    def module(self) -> nn.Module:
        """The underlying trainable module (used by the Lightning adapter)."""
        return self._net

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self._net.parameters()))

    # -- gradient-training capability --------------------------------------- #
    def _device(self) -> torch.device:
        return next(self._net.parameters()).device

    def forward_tensors(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        device = self._device()
        return self._net(input_ids.to(device), attention_mask.to(device))

    def train_forward(self, batch: Batch) -> torch.Tensor:
        if not isinstance(batch, TokenBatch):
            raise ComputeError(
                "SmilesTransformer requires a TokenBatch", context={"got": type(batch).__name__}
            )
        return self.forward_tensors(batch.input_ids, batch.attention_mask).unsqueeze(0)

    def trainable_parameters(self) -> Iterator[nn.Parameter]:
        params: Iterator[nn.Parameter] = self._net.parameters()
        return params

    def set_train_mode(self, training: bool) -> None:
        self._net.train(training)

    # -- prediction with uncertainty (N-2, MC-dropout) ---------------------- #
    def predict_with_uncertainty(self, batch: Batch) -> list[Prediction[float]]:
        if not isinstance(batch, TokenBatch):
            raise ComputeError(
                "SmilesTransformer requires a TokenBatch", context={"got": type(batch).__name__}
            )
        if batch.size == 0:
            return []
        use_dropout = self._mc_samples > 1
        # Seed MC-dropout deterministically (and restore global RNG afterward) so
        # repeated predictions — and predictions after save/load — are identical.
        rng_state = torch.get_rng_state()
        torch.manual_seed(self._seed)
        self._net.train(use_dropout)
        rows: list[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(self._mc_samples):
                rows.append(self.forward_tensors(batch.input_ids, batch.attention_mask))
        self._net.eval()
        torch.set_rng_state(rng_state)
        raw = torch.stack(rows, dim=0)  # (samples, N)
        if self._task == Task.CLASSIFICATION:
            raw = torch.sigmoid(raw)
        mean = raw.mean(dim=0).cpu().numpy()
        std = raw.std(dim=0, unbiased=False).cpu().numpy()
        return [
            Prediction(
                value=float(mean[i]),
                uncertainty=float(std[i]),
                calibration_ref=UNCALIBRATED,
                extra={"task": str(self._task), "n_samples": int(raw.shape[0])},
            )
            for i in range(mean.shape[0])
        ]

    # -- serialization ------------------------------------------------------ #
    def _config(self) -> dict[str, Any]:
        return {
            "task": str(self._task),
            "max_len": self._max_len,
            "d_model": self._d_model,
            "n_layers": self._n_layers,
            "n_heads": self._n_heads,
            "ff_dim": self._ff_dim,
            "dropout": self._dropout,
            "mc_dropout_samples": self._mc_samples,
            "gradient_checkpointing": self._gradient_checkpointing,
            "seed": self._seed,
            "name": self._name,
        }

    def save(self, path: str | Path) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(
            json.dumps(self._config(), indent=2), encoding="utf-8"
        )
        torch.save(self._net.state_dict(), directory / "weights.pt")

    @classmethod
    def load(cls, path: str | Path) -> SmilesTransformer:
        directory = Path(path)
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        model = cls(
            task=Task(cfg["task"]),
            max_len=cfg["max_len"],
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            ff_dim=cfg["ff_dim"],
            dropout=cfg["dropout"],
            mc_dropout_samples=cfg["mc_dropout_samples"],
            gradient_checkpointing=cfg["gradient_checkpointing"],
            seed=cfg["seed"],
            name=cfg["name"],
        )
        state = torch.load(directory / "weights.pt", weights_only=True)
        model._net.load_state_dict(state)
        model._net.eval()
        return model


@ModelRegistry.register("smiles-transformer")
def _build_smiles_transformer(**cfg: Any) -> SmilesTransformer:
    """Registry builder — selectable by config alone (input_dim/n_members ignored)."""
    task = cfg.get("task", "regression")
    return SmilesTransformer(
        task=task if isinstance(task, Task) else Task(task),
        max_len=int(cfg.get("max_len", 128)),
        d_model=int(cfg.get("d_model", 128)),
        n_layers=int(cfg.get("n_layers", 2)),
        n_heads=int(cfg.get("n_heads", 2)),
        ff_dim=cfg.get("ff_dim"),
        dropout=float(cfg.get("dropout", 0.1)),
        mc_dropout_samples=int(cfg.get("mc_dropout_samples", 8)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
        seed=int(cfg.get("seed", 0)),
    )
