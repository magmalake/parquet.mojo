#!/usr/bin/env python3
"""Two independent readers of the bloom filters parquet.mojo writes.

`tools/write_fixtures.mojo` writes some fixtures with a filter on every
column, dictionary-encoded (`-bloom`) and not (`-bloomplain`). Then:

* **DuckDB** reads each filter: `parquet_bloom_probe` must not exclude any
  value the row group holds, and must exclude nearly all values it does not.
  It casts the probe to the column's type and hashes that itself. It has no
  probe for a column inside a list or map, and none for the types in
  `NO_PROBE`.
* **pyarrow** has no call that reads a filter, so it writes one: for the same
  values, at the same size, parquet-cpp's bit set must equal ours, byte for
  byte. This covers every column, nested ones too, whose Parquet type pyarrow
  writes as we do.

    python tools/verify_bloom.py
"""

import glob
import io
import os
import sys

import duckdb
import pyarrow.parquet as pq

failures = []
probes = excluded = absent = same = same_size = 0
unprobed = set()
differs = set()
con = duckdb.connect()


def bitset(path_or_bytes, column):
    """The bit set of one chunk's filter: its last power-of-two bytes."""
    if column.bloom_filter_offset is None:
        return None
    at, n = column.bloom_filter_offset, column.bloom_filter_length
    raw = path_or_bytes[at : at + n]
    size = 1 << (n.bit_length() - 1)
    return raw[n - size :]


def halved(bits, size):
    """`bits` folded to `size` bytes: blocks 2k and 2k + 1 become block k.
    Either writer may have stopped shrinking a step before the other."""
    while len(bits) > size:
        blocks = [bits[i : i + 32] for i in range(0, len(bits), 32)]
        bits = b"".join(
            bytes(a | b for a, b in zip(blocks[i], blocks[i + 1]))
            for i in range(0, len(blocks), 2)
        )
    return bits


files = sorted(glob.glob("build/written/*-bloom*.parquet"))
if not files:
    sys.exit("no build/written/*-bloom*.parquet: run tools/write_fixtures.mojo")
for path in files:
    stem = os.path.basename(path)[: -len(".parquet")]
    data = open(path, "rb").read()
    f = pq.ParquetFile(path)
    table = f.read()
    columns = [f.metadata.row_group(0).column(c) for c in range(f.metadata.num_columns)]

    # pyarrow: the same bits.
    want = {c.path_in_schema: bitset(data, c) for c in columns}
    for size in sorted({len(b) for b in want.values() if b}):
        names = [k for k, b in want.items() if b and len(b) == size]
        # 80% of what the size holds at 1%, so pyarrow rounds up to the size.
        ndv = max(1, int(size * 0.8 * 0.826))
        out = io.BytesIO()
        pq.write_table(
            table.slice(0, f.metadata.row_group(0).num_rows),
            out,
            use_dictionary=stem.endswith("-bloom"),
            bloom_filter_options={k: {"ndv": ndv, "fpp": 0.01} for k in names},
        )
        theirs = pq.ParquetFile(io.BytesIO(out.getvalue())).metadata.row_group(0)
        for c in range(theirs.num_columns):
            col = theirs.column(c)
            if col.path_in_schema not in names:
                continue
            ours_type = columns[c].physical_type
            decl = f.schema.column(c).length, ours_type
            got = pq.ParquetFile(io.BytesIO(out.getvalue())).schema.column(c)
            if (got.length, got.physical_type) != decl:
                differs.add(f"{stem}.{col.path_in_schema}")
                continue
            a, b = bitset(out.getvalue(), col), want[col.path_in_schema]
            size = min(len(a), len(b))
            if halved(a, size) == halved(b, size):
                same += 1
                same_size += len(a) == len(b)
            else:
                failures.append(f"{stem}.{col.path_in_schema}: pyarrow's bits differ")

    # DuckDB: probe every distinct value, and values that are not there.
    schema = dict(
        con.execute(f"SELECT name, type FROM (DESCRIBE SELECT * FROM '{path}') "
                    "AS d(name, type, a, b, c, e)").fetchall()
    )
    for name, sql_type in schema.items():
        if not want.get(name):
            continue
        values = [
            v
            for (v,) in con.execute(
                f"""SELECT DISTINCT "{name}"::VARCHAR FROM (SELECT * FROM '{path}'
                LIMIT {f.metadata.row_group(0).num_rows})
                WHERE "{name}" IS NOT NULL LIMIT 200"""
            ).fetchall()
        ]
        try:
            for v in values:
                lit = "'" + v.replace("'", "''") + "'"
                hit = con.execute(
                    f"""SELECT bloom_filter_excludes FROM parquet_bloom_probe(
                    '{path}', '{name}', {lit}::{sql_type}) WHERE row_group_id = 0"""
                ).fetchone()[0]
                probes += 1
                if hit:
                    failures.append(f"{stem}.{name}: DuckDB excludes {v!r}")
        except duckdb.Error as e:
            unprobed.add(f"{sql_type}: {str(e).splitlines()[0][:90]}")
            continue
        if sql_type in ("BIGINT", "INTEGER", "DOUBLE", "VARCHAR"):
            for k in range(100):
                v = f"'{987_000_001 + k * 7919}'"
                absent += 1
                excluded += con.execute(
                    f"""SELECT bloom_filter_excludes FROM parquet_bloom_probe(
                    '{path}', '{name}', {v}::{sql_type}) WHERE row_group_id = 0"""
                ).fetchone()[0]

if probes < 1000 or same < 40:
    failures.append(f"too little checked: {probes} probes, {same} bit sets")
if excluded < absent * 0.95:
    failures.append(f"DuckDB excluded only {excluded} of {absent} absent values")
print(
    f"{len(files)} file(s): DuckDB found {probes} values in our filters and "
    f"excluded {excluded} of {absent} absent ones; {same} bit sets equal pyarrow's "
    f"({same_size} of them at the same size, the rest folded to the smaller)"
)
for u in sorted(unprobed):
    print("  not probed by DuckDB:", u)
if differs:
    print("  physical type differs from pyarrow's:", ", ".join(sorted(differs)))
for f in failures[:40]:
    print("FAIL", f)
sys.exit(1 if failures else 0)
