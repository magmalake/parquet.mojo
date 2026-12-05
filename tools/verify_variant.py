#!/usr/bin/env python3
"""Variant files our writer wrote, read by pyarrow and by DuckDB.

`tools/write_fixtures.mojo` writes `build/written-variant/`:

* `duckdb_unshredded.parquet`, `duckdb_shredded.parquet` — DuckDB's Variant
  fixtures read by us (the shredded one unshredded on the way in) and written
  back by our writer;
* `builder.parquet` — a `src` column of JSON text and a `v` column our
  Variant builder encoded from it.

Checked here:

* pyarrow sees every Variant group annotated `Variant(1)`, with a required
  binary `metadata` and a binary `value`, and — for the file that was
  unshredded to begin with — exactly DuckDB's bytes in both;
* DuckDB reads every Variant column of our copies as `VARIANT`, with the same
  `variant_typeof` and the same JSON, row by row, as it reads from its own
  original;
* DuckDB reads `builder.parquet`'s `v` as the JSON value in `src`.

    python tools/verify_variant.py
"""

import json
import sys

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

WRITTEN = "build/written-variant"
FIXTURES = "tests/fixtures/variant"
COLUMNS = ["obj", "num", "arr", "mixed"]

failures = []
checked = 0
con = duckdb.connect()


def variant_groups(path):
    """Top-level group name -> its schema line, from pyarrow's own print."""
    out = {}
    for line in str(pq.ParquetFile(path).schema).splitlines():
        line = line.strip()
        if line.startswith("optional group") or line.startswith("required group"):
            name = line.split()[3]
            out[name] = line
    return out


def duck_rows(path, col):
    return con.execute(
        f"SELECT typeof({col}), variant_typeof({col}), CAST({col} AS JSON) "
        f"FROM '{path}' ORDER BY id"
    ).fetchall()


for name in ("duckdb_unshredded", "duckdb_shredded"):
    ours = f"{WRITTEN}/{name}.parquet"
    theirs = f"{FIXTURES}/{name}.parquet"
    groups = variant_groups(ours)
    for col in COLUMNS:
        line = groups.get(col, "")
        if "(Variant(1))" not in line:
            failures.append(f"{name}.{col}: pyarrow sees {line!r}, no Variant(1)")
        leaves = [
            c for c in pq.ParquetFile(ours).schema if c.path.startswith(col + ".")
        ]
        names = sorted(c.path for c in leaves)
        if names != [f"{col}.metadata", f"{col}.value"]:
            failures.append(f"{name}.{col}: leaves {names}")
        a = duck_rows(ours, col)
        b = duck_rows(theirs, col)
        if any(r[0] != "VARIANT" for r in a):
            failures.append(f"{name}.{col}: DuckDB types {set(r[0] for r in a)}")
        if a != b:
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    failures.append(f"{name}.{col}[{i}]: ours {x} != DuckDB's {y}")
            if len(a) != len(b):
                failures.append(f"{name}.{col}: {len(a)} rows != {len(b)}")
        else:
            checked += len(a)
    if name == "duckdb_unshredded":
        # Passed through untouched: the same bytes as DuckDB's.
        got = pq.read_table(ours, columns=COLUMNS)
        want = pq.read_table(theirs, columns=COLUMNS)
        for col in COLUMNS:
            for part in ("metadata", "value"):
                g = got.column(col).combine_chunks().field(part)
                w = want.column(col).combine_chunks().field(part)
                if g.to_pylist() != w.to_pylist():
                    failures.append(f"{name}.{col}.{part}: bytes differ")

ours = f"{WRITTEN}/builder.parquet"
if "(Variant(1))" not in variant_groups(ours).get("v", ""):
    failures.append("builder.v: no Variant(1) annotation")
rows = con.execute(
    f"SELECT src, typeof(v), CAST(v AS JSON) FROM '{ours}'"
).fetchall()
for i, (src, t, got) in enumerate(rows):
    if t != "VARIANT":
        failures.append(f"builder[{i}]: DuckDB type {t}")
    want = json.loads(src)
    have = None if got is None else json.loads(got)
    if have != want:
        failures.append(f"builder[{i}]: DuckDB reads {got!r}, built from {src!r}")
    else:
        checked += 1

print(
    f"pyarrow {pa.__version__}, duckdb {duckdb.__version__}: "
    f"{checked} Variant value(s) read back and compared"
)
for f in failures:
    print("FAIL", f)
sys.exit(1 if failures else 0)
