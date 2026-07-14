"""The ``molaris`` command-line interface (Typer + Rich).

Individual subcommands (``data`` → ``train`` → ``eval`` → ``generate`` →
``report``) chain through a :class:`Workspace`; ``skeleton`` runs the whole loop
in one shot. Every candidate table and report ships with the mandatory caveat.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from molaris_chem import standardize
from molaris_cli import __version__
from molaris_cli.pipeline import SkeletonConfig, evaluate_predictor, run_skeleton, train_predictor
from molaris_cli.report import ReportContext, build_html_report, build_markdown_report
from molaris_cli.workspace import Workspace
from molaris_core.types import UNCALIBRATED, Prediction
from molaris_data import (
    SourceSpec,
    available_datasets,
    dataset_spec,
    detect_leakage,
    fetch_moleculenet,
    load_dataset,
)
from molaris_generate import CandidateMolecule
from molaris_tracking import FileBackend, Registry

app = typer.Typer(
    help="MOLARIS — candidate small-molecule research platform (CLI).",
    no_args_is_help=True,
    add_completion=False,
)
data_app = typer.Typer(help="Ingest, curate, and split datasets.")
registry_app = typer.Typer(help="Inspect the model registry.")
app.add_typer(data_app, name="data")
app.add_typer(registry_app, name="registry")

console = Console()

WorkdirOpt = Annotated[Path, typer.Option(help="Workspace directory.")]
SeedOpt = Annotated[int, typer.Option(help="Reproducibility seed.")]


def _render_candidates(candidates: list[CandidateMolecule]) -> None:
    table = Table(title="Top candidates (research hypotheses only)")
    table.add_column("#", justify="right")
    table.add_column("SMILES", overflow="fold")
    table.add_column("Score", justify="right")
    table.add_column("Predicted ± unc.", justify="right")
    table.add_column("Scaffold", overflow="fold")
    for i, c in enumerate(candidates, start=1):
        table.add_row(
            str(i),
            c.smiles,
            f"{c.score:.3f}",
            f"{c.prediction.value:.3f} ± {c.prediction.uncertainty:.3f}",
            c.molecule.murcko_scaffold() or "(acyclic)",
        )
    console.print(table)
    if candidates:
        console.print(f"[dim]{candidates[0].caveat}[/dim]")


@app.command()
def version() -> None:
    """Print the CLI version."""
    console.print(f"molaris {__version__}")


@data_app.command("list")
def data_list() -> None:
    """List the real (MoleculeNet) datasets that `molaris data fetch` can download."""
    table = Table(title="Available datasets")
    table.add_column("Name")
    table.add_column("Task")
    table.add_column("~Rows", justify="right")
    table.add_column("Description", overflow="fold")
    for name in available_datasets():
        spec = dataset_spec(name)
        table.add_row(name, spec.task, str(spec.n_rows), spec.description)
    console.print(table)


@data_app.command("fetch")
def data_fetch(
    name: Annotated[str, typer.Argument(help="Dataset name (see `molaris data list`).")],
    dest: Annotated[Path, typer.Option(help="Destination directory.")] = Path("data"),
    force: Annotated[bool, typer.Option(help="Re-download even if cached.")] = False,
) -> None:
    """Download a real MoleculeNet dataset into `smiles,target` form."""
    spec = dataset_spec(name)
    console.print(f"Downloading [cyan]{spec.name}[/cyan] ({spec.task}, ~{spec.n_rows} rows)...")
    path = fetch_moleculenet(name, dest, force=force)
    console.print(f"[green]Saved[/green] {path}  (task={spec.task})")
    console.print(f"Next: [bold]molaris data prepare --data {path} --task {spec.task}[/bold]")


@data_app.command("prepare")
def data_prepare(
    data: Annotated[Path, typer.Option(help="Source CSV (smiles,target).")],
    workdir: WorkdirOpt = Path("workspace"),
    task: str = "regression",
    name: str = "pdac",
    test_fraction: float = 0.25,
    seed: SeedOpt = 0,
) -> None:
    """Ingest → curate → scaffold-split and seal the split into the workspace."""
    spec = SourceSpec(path=data, task=task, name=name)  # type: ignore[arg-type]
    split, report = load_dataset(spec, test_fraction=test_fraction, seed=seed)
    leakage = detect_leakage(split, raise_on_leak=True)
    ws = Workspace(workdir)
    ws.save_split(split, task=task, name=name)  # type: ignore[arg-type]
    console.print(
        f"[green]Curated[/green] {report.n_valid} molecules "
        f"({report.n_invalid} invalid, {report.n_duplicates} duplicates)."
    )
    console.print(
        f"Split: train={len(split.train)} test={len(split.test)} leakage_clean={leakage.clean}"
    )
    console.print(f"Dataset hash: [cyan]{split.train.content_hash[:16]}[/cyan]")


@app.command()
def train(
    workdir: WorkdirOpt = Path("workspace"),
    model: str = "fingerprint-mlp",
    epochs: int = 25,
    lr: float = 5e-3,
    input_dim: int = 1024,
    seed: SeedOpt = 0,
) -> None:
    """Train the configured backend on the sealed split and save it."""
    ws = Workspace(workdir)
    split = ws.load_split()
    meta = ws.split_meta
    config = SkeletonConfig(
        data_path=Path(),
        workdir=workdir,
        model_name=model,
        input_dim=input_dim,
        epochs=epochs,
        lr=lr,
        seed=seed,
        task=str(meta["task"]),
    )
    trained, result = train_predictor(config, split)
    ws.save_model(trained)
    console.print(
        f"[green]Trained[/green] {trained.metadata.name} "
        f"({trained.num_parameters()} params); best {result.monitor}="
        f"{result.best_metric:.4f}"
    )


@app.command()
def predict(
    smiles: Annotated[list[str], typer.Argument(help="One or more SMILES strings to score.")],
    workdir: WorkdirOpt = Path("workspace"),
) -> None:
    """Score new SMILES with the trained model in the workspace (predicted value ± uncertainty)."""
    model = Workspace(workdir).load_model()
    molecules = [standardize(s) for s in smiles]
    predictions = model.predict_molecules(molecules)
    table = Table(title=f"{model.metadata.name} predictions (research use only)")
    table.add_column("SMILES", overflow="fold")
    table.add_column("Predicted", justify="right")
    table.add_column("Uncertainty", justify="right")
    for mol, pred in zip(molecules, predictions, strict=True):
        table.add_row(str(mol.canonical_smiles), f"{pred.value:.4f}", f"± {pred.uncertainty:.4f}")
    console.print(table)
    console.print("[dim]Research hypothesis only. Not a medical device.[/dim]")


@app.command("eval")
def eval_command(workdir: WorkdirOpt = Path("workspace")) -> None:
    """Evaluate the saved model on the held-out split."""
    ws = Workspace(workdir)
    metrics, calibration_error = evaluate_predictor(ws.load_model(), ws.load_split())
    for key, value in sorted(metrics.items()):
        console.print(f"  {key} = {value:.4f}")
    console.print(f"[cyan]calibration_error[/cyan] = {calibration_error:.4f}")


@app.command()
def generate(
    workdir: WorkdirOpt = Path("workspace"),
    n_candidates: int = 5,
    generations: int = 6,
    population_size: int = 30,
    seed: SeedOpt = 0,
) -> None:
    """Run a generation campaign and save ranked, filtered candidates."""
    from molaris_generate import Campaign, CampaignSpec

    ws = Workspace(workdir)
    model = ws.load_model()
    split = ws.load_split()
    spec = CampaignSpec(
        n_candidates=n_candidates,
        generations=generations,
        population_size=population_size,
        seed=seed,
    )
    result = Campaign(model, spec).run(list(split.train.molecules))
    ws.save_candidates(list(result.candidates))
    console.print(
        f"Evaluated {result.n_evaluated}, rejected {result.n_rejected}, "
        f"kept {len(result.candidates)}."
    )
    _render_candidates(list(result.candidates))


def _candidate_from_dict(d: dict[str, Any]) -> CandidateMolecule:
    return CandidateMolecule(
        molecule=standardize(str(d["smiles"])),
        score=float(d["score"]),
        prediction=Prediction(
            value=float(d["predicted_value"]),
            uncertainty=float(d["uncertainty"]),
            calibration_ref=str(d.get("calibration_ref", UNCALIBRATED)),
        ),
        score_breakdown=dict(d.get("score_breakdown", {})),
        caveat=str(d["caveat"]),
    )


@app.command()
def report(workdir: WorkdirOpt = Path("workspace")) -> None:
    """Render the candidate report (markdown + HTML) with the mandatory disclaimer."""
    ws = Workspace(workdir)
    candidates = [_candidate_from_dict(d) for d in ws.load_candidate_dicts()]
    meta = ws.split_meta
    context = ReportContext(
        dataset_hash=str(meta["train_hash"]),
        model_name=str(ws.split_meta.get("name", "model")),
        model_version=None,
        seed=int(meta["seed"]),
        metrics={},
    )
    (workdir / "report.md").write_text(build_markdown_report(candidates, context), encoding="utf-8")
    (workdir / "report.html").write_text(build_html_report(candidates, context), encoding="utf-8")
    console.print(f"[green]Wrote[/green] {workdir / 'report.md'} and report.html")


@registry_app.command("list")
def registry_list(workdir: WorkdirOpt = Path("workspace")) -> None:
    """List registered models and their stages."""
    backend = FileBackend(Workspace(workdir).runs_dir)
    models = Registry(backend).list()
    if not models:
        console.print("[yellow]No registered models.[/yellow]")
        return
    table = Table(title="Registered models")
    table.add_column("Name")
    table.add_column("Version", justify="right")
    table.add_column("Stage")
    for m in models:
        table.add_row(m.name, str(m.version), m.stage)
    console.print(table)


@app.command()
def skeleton(
    data: Annotated[Path, typer.Option(help="Source CSV (smiles,target).")],
    workdir: WorkdirOpt = Path("workspace"),
    model: str = "fingerprint-mlp",
    epochs: int = 25,
    input_dim: int = 1024,
    n_candidates: int = 5,
    seed: SeedOpt = 0,
) -> None:
    """Run the full walking skeleton: ingest → train → eval → register → generate → report."""
    config = SkeletonConfig(
        data_path=data,
        workdir=workdir,
        model_name=model,
        epochs=epochs,
        input_dim=input_dim,
        n_candidates=n_candidates,
        seed=seed,
    )
    result = run_skeleton(config)
    console.print(f"[green]Skeleton complete[/green] (run {result.run_id[:12]}).")
    console.print(
        "Held-out metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(result.metrics.items()))
    )
    console.print(
        f"Model v{result.model_version} promoted={result.promoted} "
        f"leakage_clean={result.leakage_clean}"
    )
    _render_candidates(list(result.campaign.candidates))
    console.print(f"[green]Report:[/green] {result.report_markdown_path}")


if __name__ == "__main__":  # pragma: no cover
    app()
