#!/usr/bin/env bash
set -euo pipefail

poetry run ruff check .
poetry run mypy src
poetry run pytest
if command -v cdk >/dev/null 2>&1; then
  poetry run cdk synth --quiet
else
  npx --yes aws-cdk synth --quiet
fi
