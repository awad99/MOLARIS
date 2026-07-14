"""CLI contract tests via Typer's CliRunner (exit codes + golden output)."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from molaris_chem import standardize
from molaris_cli.app import app

runner = CliRunner()
FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "pdac_activity.csv"


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "molaris" in result.stdout


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "skeleton" in result.stdout
    assert "generate" in result.stdout


def test_data_prepare_seals_split(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    result = runner.invoke(
        app, ["data", "prepare", "--data", str(FIXTURE), "--workdir", str(ws), "--seed", "0"]
    )
    assert result.exit_code == 0
    assert "leakage_clean=True" in result.stdout
    assert (ws / "train.csv").exists()
    assert (ws / "split_meta.json").exists()


def test_data_list_shows_real_datasets() -> None:
    result = runner.invoke(app, ["data", "list"])
    assert result.exit_code == 0
    assert "lipophilicity" in result.stdout


def test_registry_list_empty(tmp_path: Path) -> None:
    result = runner.invoke(app, ["registry", "list", "--workdir", str(tmp_path)])
    assert result.exit_code == 0
    assert "No registered models" in result.stdout


def test_chained_workflow(tmp_path: Path) -> None:
    ws = str(tmp_path / "ws")
    prep = runner.invoke(app, ["data", "prepare", "--data", str(FIXTURE), "--workdir", ws])
    assert prep.exit_code == 0, prep.output

    train = runner.invoke(
        app, ["train", "--workdir", ws, "--epochs", "5", "--input-dim", "256", "--seed", "0"]
    )
    assert train.exit_code == 0, train.output
    assert "Trained" in train.stdout

    ev = runner.invoke(app, ["eval", "--workdir", ws])
    assert ev.exit_code == 0, ev.output
    assert "calibration_error" in ev.stdout

    gen = runner.invoke(
        app,
        [
            "generate",
            "--workdir",
            ws,
            "--n-candidates",
            "3",
            "--generations",
            "3",
            "--population-size",
            "15",
            "--seed",
            "0",
        ],
    )
    assert gen.exit_code == 0, gen.output

    rep = runner.invoke(app, ["report", "--workdir", ws])
    assert rep.exit_code == 0, rep.output
    report = (tmp_path / "ws" / "report.md").read_text(encoding="utf-8")
    assert "§19.7" in report
    assert "NOT a medical device" in report


def test_predict_command_with_trained_workspace(tmp_path: Path) -> None:
    ws = str(tmp_path / "ws")
    runner.invoke(app, ["data", "prepare", "--data", str(FIXTURE), "--workdir", ws])
    runner.invoke(app, ["train", "--workdir", ws, "--epochs", "3", "--input-dim", "256"])
    result = runner.invoke(app, ["predict", "CCO", "c1ccccc1", "--workdir", ws])
    assert result.exit_code == 0, result.output
    assert "Predicted" in result.stdout
    assert "Not a medical device" in result.stdout


def test_transformer_workspace_round_trip(tmp_path: Path) -> None:
    """A saved smiles-transformer workspace reloads and predicts (the Colab→local path)."""
    from molaris_cli.workspace import Workspace
    from molaris_models import SmilesTransformer

    ws = Workspace(tmp_path / "ws")
    model = SmilesTransformer(max_len=48, d_model=32, n_layers=1, n_heads=2, seed=0)
    ws.save_model(model)
    reloaded = ws.load_model()
    assert reloaded.metadata.name == "smiles-transformer"
    assert len(reloaded.predict_molecules([standardize("CCO")])) == 1


def test_skeleton_command(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "skeleton",
            "--data",
            str(FIXTURE),
            "--workdir",
            str(tmp_path / "ws"),
            "--epochs",
            "5",
            "--input-dim",
            "256",
            "--n-candidates",
            "3",
            "--seed",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Skeleton complete" in result.stdout
    assert (tmp_path / "ws" / "report.md").exists()
