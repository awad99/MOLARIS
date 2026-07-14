# MOLARIS canonical dev commands (Make mirror of the justfile, for CI/Linux).
# Requires uv: https://docs.astral.sh/uv/

# Force UTF-8 stdio (harmless on Linux; avoids Windows code-page crashes in
# rich-based tools like import-linter when output is redirected).
export PYTHONUTF8 := 1

.PHONY: default install fmt lint types imports test check skeleton
default: check

install:
	uv sync

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

imports:
	uv run lint-imports

test:
	uv run pytest

check: lint types imports test

# Run the full walking skeleton on the tiny fixture (CPU, ~30s).
skeleton:
	uv run molaris skeleton --data tests/fixtures/pdac_activity.csv --workdir runs/skeleton --seed 0
