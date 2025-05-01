#!/usr/bin/env bash
# Run the full static-analysis suite locally, mirroring CI.
set -euo pipefail

echo "== ruff (lint) =="
ruff check .

echo "== ruff (format check) =="
ruff format --check .

echo "== mypy =="
mypy

echo "all checks passed"
