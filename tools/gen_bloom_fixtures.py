#!/usr/bin/env python3
"""Write tests/fixtures/bloom/: the same 6,144 rows with bloom filters from two
independent writers, pyarrow (parquet-cpp) and DuckDB.

`pixi run test` probes every value of every chunk against the filter of that
chunk. DuckDB only writes a filter for a dictionary-encoded chunk, so a row
group has 300 distinct values in 2,048 rows, which is also the smallest row
group it writes.

Run through `pixi run bloom-fixtures`.
"""

import datetime
import os
import sys
import uuid

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

OUT = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/bloom"
os.makedirs(OUT, exist_ok=True)

keys = [g * 300 + i % 300 for g in range(3) for i in range(2048)]
day = datetime.date(2020, 1, 1)
stamp = datetime.datetime(2020, 1, 1)


def column(f, t):
    return pa.array([None if k % 17 == 5 else f(k) for k in keys], t)


table = pa.table(
    {
        "i32": column(lambda k: k * 7919 - 1000, pa.int32()),
        "i64": column(lambda k: k * 1_000_000_007 - 5, pa.int64()),
        "f32": column(lambda k: k * 0.25 - 3, pa.float32()),
        "f64": column(lambda k: k * 0.1 - 3, pa.float64()),
        "s": column(lambda k: f"key-{k}" + "é" * (k % 9), pa.string()),
        "bin": column(lambda k: bytes([k % 256, 0, k // 256]), pa.binary()),
        "id": column(
            lambda k: uuid.uuid5(uuid.NAMESPACE_OID, str(k)).bytes, pa.binary(16)
        ),
        "day": column(lambda k: day + datetime.timedelta(days=k), pa.date32()),
        "ts": column(
            lambda k: stamp + datetime.timedelta(microseconds=k * 12345),
            pa.timestamp("us"),
        ),
    }
)
pq.write_table(
    table,
    f"{OUT}/pyarrow.parquet",
    row_group_size=2048,
    use_dictionary=False,
    bloom_filter_options={c: {"ndv": 300, "fpp": 0.01} for c in table.column_names},
)
con = duckdb.connect()
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = true")
# DuckDB reads a fixed-size binary as BLOB; a UUID column is what it stores in
# sixteen fixed bytes.
sql = "* REPLACE (CAST(CAST(hex(id) AS VARCHAR) AS UUID) AS id)"
con.register("t", table)
con.execute(
    f"COPY (SELECT {sql} FROM t) TO '{OUT}/duckdb.parquet' "
    "(FORMAT parquet, ROW_GROUP_SIZE 2048)"
)
for name in ("pyarrow", "duckdb"):
    md = pq.ParquetFile(f"{OUT}/{name}.parquet").metadata
    n = sum(
        md.row_group(g).column(c).bloom_filter_offset is not None
        for g in range(md.num_row_groups)
        for c in range(md.num_columns)
    )
    print(f"{name}: {md.created_by}, {md.num_row_groups} row groups, {n} filters")
