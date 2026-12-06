#!/usr/bin/env python3
"""Variant files our writer wrote, read by pyarrow and by DuckDB.

`tools/write_fixtures.mojo` writes `build/written-variant/`:

* `duckdb_unshredded.parquet`, `duckdb_shredded.parquet` — DuckDB's Variant
  fixtures read by us (the shredded one unshredded on the way in) and written
  back by our writer;
* `builder.parquet` — a `src` column of JSON text and a `v` column our
  Variant builder encoded from it;
* `shredded_objects.parquet`, `shredded_types.parquet`,
  `shredded_decimals.parquet` — Variant columns our writer shredded (objects
  with nested fields and arrays; one column per shreddable primitive type;
  decimal4, decimal8 and decimal16 values in decimal columns of precision 9,
  18, 38 and 5), each beside a `_plain` twin holding the same rows
  unshredded.

Checked here:

* pyarrow sees every Variant group annotated `Variant(1)`, with a required
  binary `metadata` and a binary `value`, and — for the file that was
  unshredded to begin with — exactly DuckDB's bytes in both;
* DuckDB reads every Variant column of our copies as `VARIANT`, with the same
  `variant_typeof` and the same JSON, row by row, as it reads from its own
  original;
* DuckDB reads `builder.parquet`'s `v` as the JSON value in `src`;
* DuckDB reads every shredded column with the same `variant_typeof` and JSON,
  row by row, as its unshredded twin, and pyarrow sees the `typed_value`
  columns holding exactly the values the shredding spec puts there.

    python tools/verify_variant.py
"""

import decimal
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

# Shredded by our writer: DuckDB must read each column as it reads the
# unshredded twin, and pyarrow — which has no Variant type and so shows the
# physical columns — must find the values where the shredding spec puts them.
def decimal_scale_only(row):
    t = row[1]
    if t is not None and t.startswith("DECIMAL("):
        t = "DECIMAL(*," + t.split(",", 1)[1]
    return (row[0], t, row[2])


SHREDDED = {
    "shredded_objects": ["v"],
    "shredded_types": [f"t{i}" for i in range(15)],
    "shredded_decimals": ["d9", "d18", "d38", "d5"],
}
for name, cols in SHREDDED.items():
    ours = f"{WRITTEN}/{name}.parquet"
    twin = f"{WRITTEN}/{name}_plain.parquet"
    groups = variant_groups(ours)
    paths = [c.path for c in pq.ParquetFile(ours).schema]
    for col in cols:
        if "(Variant(1))" not in groups.get(col, ""):
            failures.append(f"{name}.{col}: no Variant(1) annotation")
        if not any(p.startswith(f"{col}.typed_value") for p in paths):
            failures.append(f"{name}.{col}: no typed_value column")
        # DuckDB names a decimal's type by the precision of the column it
        # came from — the shredded column's DECIMAL(20, 2) — and gives an
        # unshredded decimal16 DECIMAL(38, 2): the same value, so only the
        # scale is compared there.
        a = [decimal_scale_only(r) for r in duck_rows(ours, col)]
        b = [decimal_scale_only(r) for r in duck_rows(twin, col)]
        if a != b or len(a) == 0:
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    failures.append(f"{name}.{col}[{i}]: shredded {x} != plain {y}")
            if len(a) != len(b):
                failures.append(f"{name}.{col}: {len(a)} rows != {len(b)}")
        else:
            checked += len(a)


def present(arr):
    return [i for i in range(len(arr)) if arr[i].is_valid]


v = pq.read_table(f"{WRITTEN}/shredded_objects.parquet").column("v")
v = v.combine_chunks()
tv = v.field("typed_value")
layout = {
    "value present": (present(v.field("value")), [1, 7, 8, 9]),
    "typed_value present": (present(tv), [0, 1, 2, 3, 4, 5, 6, 11, 12]),
    "a.typed_value": (tv.field("a").field("typed_value").to_pylist()[:3], [1, 2, None]),
    "a.value present": (present(tv.field("a").field("value")), [2, 3, 11]),
    "c.x.typed_value": (
        tv.field("c").field("typed_value").field("x").field("typed_value").to_pylist(),
        [1.5, None, None, None, None, None, None, None, None, None, None, None, 2.5],
    ),
    "t.typed_value": (
        [
            None if r is None else [e["typed_value"] for e in r]
            for r in tv.field("t").field("typed_value").to_pylist()
        ],
        [["p", "q"], None, None, None, ["s", None, None, None, None], [],
         None, None, None, None, None, None, ["only"]],
    ),
}
for what, (got, want) in layout.items():
    if got != want:
        failures.append(f"shredded_objects.v {what}: pyarrow sees {got}, want {want}")
    else:
        checked += 1
types = pq.read_table(f"{WRITTEN}/shredded_types.parquet")
for i in range(15):
    col = types.column(f"t{i}").combine_chunks()
    if present(col.field("typed_value")) != [0] or present(col.field("value")) != [1]:
        failures.append(
            f"shredded_types.t{i}: typed rows {present(col.field('typed_value'))}, "
            f"value rows {present(col.field('value'))}"
        )
    else:
        checked += 1

# Decimals: the physical type the shredding spec gives each precision, and
# which rows went to `typed_value` — the scale-2 values whose digits fit.
DECIMAL_ROWS = [
    ("1.23", 2), ("-9999999.99", 2), ("10000000.00", 2),
    ("-9999999999999999.99", 2), ("1.25", 2), ("10000000000000000.00", 2),
    ("1000000000000000000.01", 2), ("1.234", 3), ("1.234", 3), ("0.00", 2),
]
dec_file = f"{WRITTEN}/shredded_decimals.parquet"
dec_schema = pq.ParquetFile(dec_file).schema
dec_table = pq.read_table(dec_file)
for p, physical in ((9, "INT32"), (18, "INT64"), (38, "FIXED_LEN_BYTE_ARRAY"), (5, "INT32")):
    col = f"d{p}"
    leaf = next(c for c in dec_schema if c.path == f"{col}.typed_value")
    if leaf.physical_type != physical or leaf.logical_type.type != "DECIMAL":
        failures.append(
            f"shredded_decimals.{col}: typed_value is {leaf.physical_type} "
            f"{leaf.logical_type}, want {physical} DECIMAL"
        )
    want = []
    for text, scale in DECIMAL_ROWS:
        d = decimal.Decimal(text)
        digits = len(d.as_tuple().digits) if d != 0 else 1
        want.append(d if scale == 2 and digits <= p else None)
    want += [None, None]
    got = dec_table.column(col).combine_chunks().field("typed_value").to_pylist()
    if got != want:
        failures.append(f"shredded_decimals.{col}: typed_value {got}, want {want}")
    else:
        checked += 1

print(
    f"pyarrow {pa.__version__}, duckdb {duckdb.__version__}: "
    f"{checked} Variant value(s) read back and compared"
)
for f in failures:
    print("FAIL", f)
sys.exit(1 if failures else 0)
