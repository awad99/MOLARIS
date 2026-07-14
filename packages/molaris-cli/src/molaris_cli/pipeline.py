"""The walking-skeleton pipeline: ingest → train → eval → register → generate → report.

These are plain functions (no Typer) — the same package-level calls a worker task
would make — so the CLI and the end-to-end test share one implementation.
``run_skeleton`` wires them into the full loop under a tracking run that captures
lineage (dataset hash → model → campaign → candidates), and every stage upholds
the invariants: uncertainty is structural (N-2), only valid molecules persist
(N-4), and every candidate/report carries the caveat (N-7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from molaris_cli.report import ReportContext, build_html_report, build_markdown_report
from molaris_core.config import RunSnapshot, load_settings
from molaris_core.types import Artifact
from molaris_data import DatasetSplit, SourceSpec, detect_leakage, load_dataset
from molaris_eval import (
    ResearchPromotionGate,
    classification_calibration,
    classification_metrics,
    gate_metrics,
    regression_calibration,
    regression_metrics,
)
from molaris_generate import CAVEAT, Campaign, CampaignResult, CampaignSpec
from molaris_models import Model, ModelRegistry, Task
from molaris_tracking import FileBackend, ModelCard, Registry, start_run
from molaris_train import Callback, EarlyStopping, TrainConfig, Trainer, TrainResult

__all__ = ["SkeletonConfig", "SkeletonResult", "run_skeleton"]


@dataclass(frozen=True, slots=True)
class SkeletonConfig:
    """All knobs for a reproducible end-to-end skeleton run."""

    data_path: Path
    workdir: Path
    task: str = "regression"
    name: str = "pdac"
    model_name: str = "fingerprint-mlp"
    input_dim: int = 1024
    epochs: int = 25
    lr: float = 5e-3
    batch_size: int = 8
    n_members: int = 3
    seed: int = 0
    test_fraction: float = 0.25
    n_candidates: int = 5
    generations: int = 6
    population_size: int = 30


@dataclass(slots=True)
class SkeletonResult:
    """Everything the loop produced (for the CLI to render and the E2E to assert)."""

    split: DatasetSplit
    model: Model
    metrics: dict[str, float]
    calibration_error: float
    leakage_clean: bool
    model_version: int | None
    promoted: bool
    campaign: CampaignResult
    report_markdown_path: Path
    report_html_path: Path
    top_candidate_hash: str | None
    run_id: str
    dataset_hash: str = field(default="")


def prepare_data(config: SkeletonConfig) -> DatasetSplit:
    """Ingest → curate → scaffold-split, with a standing leakage assertion (R1)."""
    spec = SourceSpec(path=config.data_path, task=config.task, name=config.name)  # type: ignore[arg-type]
    split, _report = load_dataset(spec, test_fraction=config.test_fraction, seed=config.seed)
    detect_leakage(split, raise_on_leak=True)
    return split


def train_predictor(
    config: SkeletonConfig, split: DatasetSplit, run: object | None = None
) -> tuple[Model, TrainResult]:
    """Build the configured backend and train it on the sealed split."""
    model = ModelRegistry.build(
        config.model_name,
        {
            "input_dim": config.input_dim,
            "n_members": config.n_members,
            "seed": config.seed,
            "task": config.task,
        },
    )
    callbacks: list[Callback] = [EarlyStopping(patience=8)]
    if run is not None:
        from molaris_train import TrackingCallback

        callbacks.append(TrackingCallback(run))
    trainer = Trainer(
        TrainConfig(
            epochs=config.epochs, lr=config.lr, batch_size=config.batch_size, seed=config.seed
        ),
        callbacks=callbacks,
    )
    result = trainer.fit(model, split.train, val=split.test)
    return model, result


def evaluate_predictor(model: Model, split: DatasetSplit) -> tuple[dict[str, float], float]:
    """Compute held-out metrics + a calibration error (R2 guard)."""
    predictions = model.predict_molecules(split.test.molecules)
    values = [p.value for p in predictions]
    uncertainties = [p.uncertainty for p in predictions]
    targets = list(split.test.targets)

    if model.metadata.task == Task.CLASSIFICATION:
        metrics = classification_metrics(targets, values).as_dict()
        calibration = classification_calibration(values, targets)
    else:
        metrics = regression_metrics(targets, values).as_dict()
        calibration = regression_calibration(targets, values, uncertainties)
    metrics["calibration_error"] = calibration.calibration_error
    return metrics, calibration.calibration_error


def register_and_promote(
    backend: FileBackend,
    model: Model,
    config: SkeletonConfig,
    split: DatasetSplit,
    metrics: dict[str, float],
    calibration_error: float,
    leakage_clean: bool,
    run_id: str,
) -> tuple[int, bool]:
    """Register the model with a card + gate metrics, then attempt research promotion."""
    model_dir = config.workdir / "model"
    model.save(model_dir)
    # Content-address a representative model file for lineage.
    representative = next(
        (p for p in ("weights.pt", "forest.joblib", "config.json") if (model_dir / p).exists()),
        "config.json",
    )
    artifact: Artifact = backend.store.put_file(model_dir / representative)

    card = ModelCard(
        name=config.model_name,
        task=config.task,
        description=f"MOLARIS reference backend for {config.name}",
        training_data_hash=split.train.content_hash,
        caveat=CAVEAT,
    )
    registry = Registry(backend, gate=ResearchPromotionGate())
    registered = registry.register(
        config.model_name,
        artifact=artifact,
        model_card=card,
        metrics={
            **metrics,
            **gate_metrics(calibration_error=calibration_error, leakage_clean=leakage_clean),
        },
        lineage=[split.train.content_hash, split.test.content_hash],
        run_id=run_id,
    )
    try:
        registry.promote(config.model_name, registered.version, "production_research")
        promoted = True
    except Exception:
        # Miscalibration on tiny fixtures may block promotion; the loop still
        # completes and reports the candidate (staged, not production).
        promoted = False
    return registered.version, promoted


def generate_candidates(
    model: Model, config: SkeletonConfig, split: DatasetSplit
) -> CampaignResult:
    """Run a generation campaign seeded from the (filter-friendly) training molecules."""
    spec = CampaignSpec(
        n_candidates=config.n_candidates,
        population_size=config.population_size,
        generations=config.generations,
        seed=config.seed,
    )
    seeds = list(split.train.molecules)
    return Campaign(model, spec).run(seeds)


def write_reports(
    campaign: CampaignResult, context: ReportContext, workdir: Path
) -> tuple[Path, Path]:
    """Write markdown + HTML candidate reports (with the mandatory disclaimer)."""
    workdir.mkdir(parents=True, exist_ok=True)
    md = build_markdown_report(campaign.candidates, context)
    html = build_html_report(campaign.candidates, context)
    md_path = workdir / "report.md"
    html_path = workdir / "report.html"
    md_path.write_text(md, encoding="utf-8")
    html_path.write_text(html, encoding="utf-8")
    return md_path, html_path


def run_skeleton(config: SkeletonConfig) -> SkeletonResult:
    """Run the entire ingest→…→report loop under one tracked, reproducible run."""
    config.workdir.mkdir(parents=True, exist_ok=True)
    backend = FileBackend(config.workdir / "runs")
    settings = load_settings(overrides={"seed": config.seed})
    snapshot = RunSnapshot.freeze(settings)

    split = prepare_data(config)
    leakage_clean = detect_leakage(split).clean

    with start_run(backend, name=f"skeleton:{config.name}", snapshot=snapshot) as run:
        run.set_lineage([split.train.content_hash, split.test.content_hash])
        run.log_params(
            {
                "model": config.model_name,
                "seed": config.seed,
                "epochs": config.epochs,
                "input_dim": config.input_dim,
            }
        )

        model, _train_result = train_predictor(config, split, run)
        metrics, calibration_error = evaluate_predictor(model, split)
        run.log_metrics(metrics)

        version, promoted = register_and_promote(
            backend, model, config, split, metrics, calibration_error, leakage_clean, run.run_id
        )
        campaign = generate_candidates(model, config, split)
        top_hash = campaign.top.molecule.inchikey if campaign.top else None
        run.log_metrics(
            {
                "n_candidates": float(len(campaign.candidates)),
                "n_rejected": float(campaign.n_rejected),
            }
        )

        context = ReportContext(
            dataset_hash=split.train.content_hash,
            model_name=config.model_name,
            model_version=version,
            seed=config.seed,
            metrics=metrics,
        )
        md_path, html_path = write_reports(campaign, context, config.workdir)
        run_id = run.run_id

    return SkeletonResult(
        split=split,
        model=model,
        metrics=metrics,
        calibration_error=calibration_error,
        leakage_clean=leakage_clean,
        model_version=version,
        promoted=promoted,
        campaign=campaign,
        report_markdown_path=md_path,
        report_html_path=html_path,
        top_candidate_hash=top_hash,
        run_id=run_id,
        dataset_hash=split.train.content_hash,
    )
