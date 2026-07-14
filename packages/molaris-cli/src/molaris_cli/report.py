"""Candidate report rendering (markdown + HTML) with the mandatory disclaimer.

Every report leads with the §19.7 non-medical-claims disclaimer and shows, per
candidate, the predicted value **± uncertainty**, the score breakdown, the
scaffold, and provenance (dataset/model hashes). The disclaimer is not optional:
:func:`build_markdown_report` refuses to render a report without it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from molaris_core.errors import SafetyPolicyError
from molaris_generate import CandidateMolecule

__all__ = ["ReportContext", "build_html_report", "build_markdown_report"]

DISCLAIMER = (
    "**RESPONSIBLE-USE DISCLAIMER (SRS §19.7).** MOLARIS is a research "
    "hypothesis-generation platform. The molecules below are AI-generated "
    "*candidates*, NOT drugs, diagnoses, or treatment recommendations, and "
    "MOLARIS is NOT a medical device. Every prediction carries quantified "
    "uncertainty and requires independent experimental validation before any "
    "downstream use."
)


@dataclass(frozen=True, slots=True)
class ReportContext:
    """Provenance shown in the report header."""

    dataset_hash: str
    model_name: str
    model_version: int | None
    seed: int
    metrics: dict[str, float]


def build_markdown_report(candidates: Sequence[CandidateMolecule], context: ReportContext) -> str:
    """Render a markdown candidate report. Raises if any candidate lacks a caveat."""
    for candidate in candidates:
        if not candidate.caveat.strip():
            raise SafetyPolicyError("A candidate is missing its caveat; refusing to render report")

    lines: list[str] = []
    lines.append("# MOLARIS candidate report")
    lines.append("")
    lines.append(DISCLAIMER)
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append(f"- **Dataset hash:** `{context.dataset_hash}`")
    version = "unregistered" if context.model_version is None else f"v{context.model_version}"
    lines.append(f"- **Model:** {context.model_name} ({version})")
    lines.append(f"- **Seed:** {context.seed}")
    if context.metrics:
        rendered = ", ".join(f"{k}={v:.4f}" for k, v in sorted(context.metrics.items()))
        lines.append(f"- **Held-out metrics:** {rendered}")
    lines.append("")
    lines.append("## Ranked candidates")
    lines.append("")
    lines.append("| # | SMILES | Score | Predicted ± uncertainty | Scaffold |")
    lines.append("|---|--------|------:|-------------------------|----------|")
    for i, candidate in enumerate(candidates, start=1):
        pred = candidate.prediction
        lines.append(
            f"| {i} | `{candidate.smiles}` | {candidate.score:.3f} | "
            f"{pred.value:.3f} ± {pred.uncertainty:.3f} | "
            f"`{candidate.molecule.murcko_scaffold() or '(acyclic)'}` |"
        )
    lines.append("")
    lines.append("## Per-candidate caveat")
    lines.append("")
    if candidates:
        lines.append(f"> {candidates[0].caveat}")
    lines.append("")
    return "\n".join(lines)


def build_html_report(candidates: Sequence[CandidateMolecule], context: ReportContext) -> str:
    """Render a minimal self-contained HTML report."""
    rows = "\n".join(
        f"<tr><td>{i}</td><td><code>{c.smiles}</code></td>"
        f"<td>{c.score:.3f}</td>"
        f"<td>{c.prediction.value:.3f} &plusmn; {c.prediction.uncertainty:.3f}</td>"
        f"<td><code>{c.molecule.murcko_scaffold() or '(acyclic)'}</code></td></tr>"
        for i, c in enumerate(candidates, start=1)
    )
    caveat = candidates[0].caveat if candidates else ""
    metrics = ", ".join(f"{k}={v:.4f}" for k, v in sorted(context.metrics.items()))
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>MOLARIS candidate report</title></head><body>"
        "<h1>MOLARIS candidate report</h1>"
        f"<p style='border:2px solid #b00;padding:8px'><strong>Disclaimer.</strong> "
        f"{DISCLAIMER.replace('**', '')}</p>"
        f"<h2>Provenance</h2><ul>"
        f"<li>Dataset hash: <code>{context.dataset_hash}</code></li>"
        f"<li>Model: {context.model_name}</li><li>Seed: {context.seed}</li>"
        f"<li>Held-out metrics: {metrics}</li></ul>"
        "<h2>Ranked candidates</h2>"
        "<table border='1' cellpadding='4'><tr><th>#</th><th>SMILES</th><th>Score</th>"
        "<th>Predicted &plusmn; uncertainty</th><th>Scaffold</th></tr>"
        f"{rows}</table>"
        f"<h2>Caveat</h2><blockquote>{caveat}</blockquote>"
        "</body></html>"
    )
