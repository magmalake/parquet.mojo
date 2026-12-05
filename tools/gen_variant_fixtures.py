#!/usr/bin/env python3
"""Write the DuckDB-made Variant fixtures in tests/fixtures/variant/.

DuckDB is the independent Variant implementation here: it writes the
`VARIANT` annotation, the binary encoding and (by default) shredded columns,
and it reads them back. Two files hold the same rows:

* `duckdb_unshredded.parquet` — shredding off (`SHREDDING {col: 'VARIANT'}`):
  each column is a plain
  `metadata`/`value` group.
* `duckdb_shredded.parquet` — DuckDB's default shredding: a `typed_value`
  beside `value`, inferred per column.

`duckdb.expected.json` is what DuckDB itself reads out of the shredded file,
per column and row: `[variant_typeof(v), CAST(v AS JSON)]`, or null for a
NULL row. `pixi run test` reads both files and compares with it;
`pixi run verify-written` has DuckDB read what our writer wrote from them.

Run through `pixi run variant-fixtures`, which builds a throwaway uv venv.
"""

import json
import os
import sys

import duckdb

OUT = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/variant"
os.makedirs(OUT, exist_ok=True)

ROWS = """
SELECT * FROM (VALUES
  (0,
   '{"id": 1, "name": "ada", "tags": ["x", "y"], "score": 9.5}'::JSON::VARIANT,
   1::VARIANT, [1, 2, 3]::VARIANT,
   NULL::VARIANT),
  (1,
   '{"id": 2, "name": "bob", "tags": [], "extra": {"deep": [true, null]}}'::JSON::VARIANT,
   300::VARIANT, [4]::VARIANT,
   true::VARIANT),
  (2,
   '{"id": 3, "name": null, "tags": ["z"]}'::JSON::VARIANT,
   'not a number'::VARIANT, '[5, "six", null, {"seven": 7}]'::JSON::VARIANT,
   false::VARIANT),
  (3,
   NULL::VARIANT,
   NULL::VARIANT, NULL::VARIANT,
   'null'::JSON::VARIANT),
  (4,
   '"just a string"'::JSON::VARIANT,
   'null'::JSON::VARIANT, '[]'::JSON::VARIANT,
   127::TINYINT::VARIANT),
  (5,
   '{"id": 6, "name": "Ωμέγα 🐢", "tags": ["a", "b", "c"], "score": -0.25}'::JSON::VARIANT,
   (-2147483648)::INTEGER::VARIANT, [-1, 0, 1]::VARIANT,
   (-32768)::SMALLINT::VARIANT),
  (6,
   '{}'::JSON::VARIANT,
   9007199254740993::BIGINT::VARIANT, '[[1, 2], [3]]'::JSON::VARIANT,
   9223372036854775807::BIGINT::VARIANT),
  (7,
   '{"id": 8, "name": "eve", "tags": ["q"], "score": 1e300}'::JSON::VARIANT,
   42::VARIANT, [8, 9]::VARIANT,
   1.5::DOUBLE::VARIANT),
  (8,
   '{"id": 9, "name": "a string that is comfortably longer than sixty-four bytes, to leave the short-string form"}'::JSON::VARIANT,
   43::VARIANT, [10]::VARIANT,
   0.25::FLOAT::VARIANT),
  (9,
   '{"id": 10, "name": "x", "tags": ["r"]}'::JSON::VARIANT,
   44::VARIANT, [11, 12]::VARIANT,
   123.45::DECIMAL(5, 2)::VARIANT),
  (10,
   '{"id": 11, "name": "y", "tags": ["s"]}'::JSON::VARIANT,
   45::VARIANT, [13]::VARIANT,
   12345678901234567890.123::DECIMAL(38, 3)::VARIANT),
  (11,
   '{"id": 12, "name": "z", "tags": ["t"]}'::JSON::VARIANT,
   46::VARIANT, [14]::VARIANT,
   DATE '2025-04-16'::VARIANT),
  (12,
   '{"id": 13, "name": "w", "tags": ["u"]}'::JSON::VARIANT,
   47::VARIANT, [15]::VARIANT,
   TIMESTAMP '2025-04-16 12:34:56.78'::VARIANT),
  (13,
   '{"id": 14, "name": "v", "tags": ["v"]}'::JSON::VARIANT,
   48::VARIANT, [16]::VARIANT,
   TIMESTAMPTZ '2025-04-16 12:34:56.78+00'::VARIANT),
  (14,
   '{"id": 15, "name": "u", "tags": ["w"]}'::JSON::VARIANT,
   49::VARIANT, [17]::VARIANT,
   TIME '12:33:54.123456'::VARIANT),
  (15,
   '{"id": 16, "name": "t", "tags": ["x"]}'::JSON::VARIANT,
   50::VARIANT, [18]::VARIANT,
   '\\x01\\xff\\x00'::BLOB::VARIANT),
  (16,
   '{"id": 17, "name": "s", "tags": ["y"]}'::JSON::VARIANT,
   51::VARIANT, [19]::VARIANT,
   UUID 'f24f9b64-81fa-49d1-b74e-8c09a6e31c56'::VARIANT),
  (17,
   '{"id": 18, "name": "r", "tags": ["z"]}'::JSON::VARIANT,
   52::VARIANT, [20]::VARIANT,
   'a string that is comfortably longer than sixty-four bytes, to leave the short-string form'::VARIANT)
) AS t(id, obj, num, arr, mixed)
ORDER BY id
"""

COLUMNS = ["obj", "num", "arr", "mixed"]

con = duckdb.connect()
print(f"duckdb {duckdb.__version__} -> {OUT}")
# A column "shredded" as VARIANT is written unshredded.
plain = ", ".join(f"{c}: 'VARIANT'" for c in COLUMNS)
con.execute(
    f"COPY ({ROWS}) TO '{OUT}/duckdb_unshredded.parquet' "
    f"(FORMAT parquet, SHREDDING {{{plain}}})"
)
con.execute("SET variant_minimum_shredding_size = 0")
con.execute(
    f"COPY ({ROWS}) TO '{OUT}/duckdb_shredded.parquet' (FORMAT parquet)"
)

expected = {}
for name in ("duckdb_unshredded", "duckdb_shredded"):
    got = {}
    for c in COLUMNS:
        rows = con.execute(
            f"SELECT CASE WHEN {c} IS NULL THEN NULL "
            f"ELSE [variant_typeof({c}), CAST({c} AS JSON)::VARCHAR] END "
            f"FROM '{OUT}/{name}.parquet' ORDER BY id"
        ).fetchall()
        got[c] = [r[0] for r in rows]
    expected[name] = got
if expected["duckdb_unshredded"] != expected["duckdb_shredded"]:
    sys.exit("DuckDB reads its shredded and unshredded files differently")

with open(f"{OUT}/duckdb.expected.json", "w") as f:
    json.dump(
        {"duckdb": duckdb.__version__, "columns": COLUMNS,
         "rows": expected["duckdb_shredded"]},
        f, indent=1, ensure_ascii=False,
    )
    f.write("\n")

import pyarrow.parquet as pq  # noqa: E402

for name in ("duckdb_unshredded", "duckdb_shredded"):
    path = f"{OUT}/{name}.parquet"
    print(f"  {name}.parquet {os.path.getsize(path):>7,d} bytes")
    shape = [c.path for c in pq.ParquetFile(path).schema]
    print("   ", len(shape), "leaf columns")
