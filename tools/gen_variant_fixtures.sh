#!/usr/bin/env bash
# Regenerate tests/fixtures/variant/ with DuckDB (needs `uv` on PATH).
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${TMPDIR:-/tmp}/parquet-mojo-fixtures-venv"
uv venv --quiet --allow-existing "$VENV" 2>/dev/null || uv venv --quiet "$VENV"
VIRTUAL_ENV="$VENV" uv pip install --quiet 'pyarrow>=21,<26' 'duckdb==2.0.1'
"$VENV/bin/python" tools/gen_variant_fixtures.py tests/fixtures/variant
