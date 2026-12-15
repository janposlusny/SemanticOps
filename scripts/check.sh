#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

uv lock --check
uv run prek run --all-files --show-diff-on-failure
uv run lint-imports --no-logo --no-cache
uv run vulture
uv run mypy src tests examples
uv run python scripts/size.py

# The demos reset their data directory. Keep both away from the user's workspace.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export COVERAGE_FILE="$scratch/.coverage"
uv run pytest -v --cov=src/semanticops --cov-report=term-missing --durations=3

# Run one demo from the built wheel, outside the checkout, so packaged data cannot go missing.
uv build --wheel --out-dir "$scratch/dist" --quiet
(cd "$scratch" && uv run --isolated --no-project --python 3.12 --with dist/semanticops-*.whl \
    semanticops demo --data-dir "$scratch/happy")
uv run semanticops demo --failures --data-dir "$scratch/failures"
