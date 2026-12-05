# DuckDB Variant fixtures — provenance

Written by `tools/gen_variant_fixtures.py` with **DuckDB 2.0.1** — an
implementation of the Variant encoding and of Variant shredding that this
repository did not write — and regenerated with `pixi run variant-fixtures`
(needs `uv`).

| file | bytes | rows | covers |
|---|---:|---:|---|
| `duckdb_unshredded.parquet` | 2,876 | 18 | four `VARIANT` columns written unshredded (`SHREDDING {col: 'VARIANT'}`): objects, integers, arrays, and one of every type DuckDB has a Variant encoding for |
| `duckdb_shredded.parquet` | 6,109 | 18 | the same rows with DuckDB's default shredding: an object shredded into five fields (one a nested object holding a list, one a list), an `int32`, a list of `int32`, a `boolean` — with values that do not fit the shredded type left in `value` |
| `duckdb.expected.json` | | | what DuckDB itself reads from both files: per column and row, `variant_typeof` and the value as JSON, or null |

The generator refuses to write the expectations unless DuckDB reads its
shredded and unshredded files the same.
