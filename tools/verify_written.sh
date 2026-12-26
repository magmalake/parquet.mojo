#!/usr/bin/env bash
# Write every fixture back out through our writer, then have pyarrow read it.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/written build/written-variant
mojo build tools/write_fixtures.mojo -I src -I tests \
    -I ../arrow-mlake.mojo/src -I ../memory-region.mojo/src -I ../threads.mojo/src -I $THREADS_COMPAT -I ../thrift.mojo/src -I ../hashes.mojo/src \
    -I ../snappy.mojo/src -I ../deflate.mojo/src -I ../zstd.mojo/src -I ../lz4.mojo/src -I ../brotli.mojo/src -o build/write-fixtures
./build/write-fixtures > /dev/null
VENV="${TMPDIR:-/tmp}/parquet-mojo-fixtures-venv"
uv venv --quiet --python 3.14 --allow-existing "$VENV" 2>/dev/null || uv venv --quiet --python 3.14 "$VENV"
VIRTUAL_ENV="$VENV" uv pip install --quiet 'pyarrow>=21,<26' 'duckdb>=2,<3'
"$VENV/bin/python" tools/verify_written.py
"$VENV/bin/python" tools/verify_variant.py
"$VENV/bin/python" tools/verify_bloom.py
