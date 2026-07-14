# MOLARIS canonical dev commands. Run `just` to see the default (full check).
# Requires: uv (https://docs.astral.sh/uv/). `just install` bootstraps the env.

set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# Force UTF-8 stdio so rich-based tools (e.g. import-linter) don't crash on
# Windows consoles with a non-UTF-8 code page when output is redirected.
export PYTHONUTF8 := "1"

# Full quality gate (what CI runs).
default: check

# Create/refresh the workspace virtualenv with all dev tools.
install:
    uv sync

# Auto-format and auto-fix.
fmt:
    uv run ruff format .
    uv run ruff check --fix .

# Lint (no changes).
lint:
    uv run ruff check .
    uv run ruff format --check .

# Static type check (strict).
types:
    uv run mypy

# Enforce the package dependency DAG.
imports:
    uv run lint-imports

# Run the test suite with coverage gate.
test:
    uv run pytest

# Everything CI checks, in order.
check: lint types imports test

# Run the full walking skeleton on the tiny fixture (CPU, ~30s).
skeleton:
    uv run molaris skeleton --data tests/fixtures/pdac_activity.csv --workdir runs/skeleton --seed 0
