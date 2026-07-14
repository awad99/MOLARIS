"""End-to-end walking-skeleton test — the loop and its invariants.

Runs ingest → curate → split → train → eval → register → generate → report on the
tiny sealed fixture and asserts the SRS invariants hold on the whole surface:
reproducibility (N-3), structural uncertainty (N-2), the responsible-use caveat
(N-1/N-7), and validity-at-the-boundary (N-4).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from molaris_chem import standardize
from molaris_cli.pipeline import SkeletonConfig, run_skeleton
from molaris_tracking import FileBackend

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pdac_activity.csv"


def _fast_config(workdir: Path, *, seed: int = 0) -> SkeletonConfig:
    return SkeletonConfig(
        data_path=FIXTURE,
        workdir=workdir,
        epochs=8,
        input_dim=256,
        n_members=2,
        generations=4,
        population_size=20,
        n_candidates=5,
        seed=seed,
    )


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    workdir = tmp_path_factory.mktemp("skeleton")
    return run_skeleton(_fast_config(workdir, seed=0))


def test_skeleton_produces_candidates(result) -> None:  # type: ignore[no-untyped-def]
    assert len(result.campaign.candidates) >= 1


def test_every_candidate_has_finite_uncertainty(result) -> None:  # type: ignore[no-untyped-def]
    """N-2: every persisted prediction carries a finite, non-negative uncertainty."""
    for candidate in result.campaign.candidates:
        assert math.isfinite(candidate.prediction.value)
        assert math.isfinite(candidate.prediction.uncertainty)
        assert candidate.prediction.uncertainty >= 0.0


def test_every_candidate_and_report_carry_caveat(result) -> None:  # type: ignore[no-untyped-def]
    """N-1/N-7: every candidate and the report carry the caveat/disclaimer."""
    for candidate in result.campaign.candidates:
        assert candidate.caveat.strip()
    report = result.report_markdown_path.read_text(encoding="utf-8")
    assert "§19.7" in report
    assert "NOT a medical device" in report
    assert result.report_html_path.exists()


def test_no_invalid_molecule_persisted(result) -> None:  # type: ignore[no-untyped-def]
    """N-4: every candidate SMILES re-standardizes to the same identity."""
    for candidate in result.campaign.candidates:
        assert standardize(candidate.smiles).inchikey == candidate.molecule.inchikey


def test_split_is_leakage_free(result) -> None:  # type: ignore[no-untyped-def]
    assert result.leakage_clean


def test_run_captured_lineage(result) -> None:  # type: ignore[no-untyped-def]
    """N-3: the tracking run records the dataset lineage and completes."""
    backend = FileBackend(result.split and (result.report_markdown_path.parent / "runs"))
    run = backend.load_run(result.run_id)
    assert run.status == "completed"
    assert result.dataset_hash in run.lineage


def test_promotion_gate_was_exercised(result) -> None:  # type: ignore[no-untyped-def]
    # The gate returns a boolean decision (blocked here — tiny data is miscalibrated).
    assert isinstance(result.promoted, bool)
    assert result.model_version == 1


def test_skeleton_is_reproducible(tmp_path: Path) -> None:
    """N-3: same seed ⇒ identical top-candidate hash and metrics."""
    a = run_skeleton(_fast_config(tmp_path / "a", seed=11))
    b = run_skeleton(_fast_config(tmp_path / "b", seed=11))
    assert a.top_candidate_hash == b.top_candidate_hash
    assert a.metrics["rmse"] == pytest.approx(b.metrics["rmse"])
    assert a.split.train.content_hash == b.split.train.content_hash
