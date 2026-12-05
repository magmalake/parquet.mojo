"""Round-trip every fixture through our writer into `build/written/`.

`tools/verify_written.py` then has pyarrow read both the original and our copy
and asserts they hold the same values — the other half of the parity contract,
because a writer that only its own reader can read is not a Parquet writer.

```console
mojo build tools/write_fixtures.mojo -I src … -o build/write-fixtures
./build/write-fixtures
```
"""

from fixtures_list import core_fixtures
from parquet import (
    AT_UTF8,
    ArrayArena,
    ArrayData,
    ArrowType,
    ParquetReader,
    ParquetWriter,
    WriterOptions,
)
from parquet.variant_arrow import VariantColumnBuilder
from thrift import CompressionCodec


def write_bytes(path: StringSpan, data: Span[UInt8, _]) raises:
    var f = open(String(path), "w")
    f.write_bytes(data)
    f^.close()


def round_trip(
    name: StringSpan, var options: WriterOptions, suffix: StringSpan
) raises:
    var r = ParquetReader.open(String("tests/fixtures/", name, ".parquet"))
    var t = r.read_table()
    var w = ParquetWriter(options^)
    w.add_metadata("writer", "parquet.mojo")
    for b in t.batches:
        w.write_batch(b.arena, b.roots)
    var bytes = w^.finish()
    var out = String("build/written/", name, suffix, ".parquet")
    write_bytes(out, Span(bytes))
    print(out, len(bytes), "bytes")


def variant_round_trip(name: StringSpan) raises:
    """A DuckDB Variant fixture read (and unshredded) by us, then written by
    us; `tools/verify_variant.py` has DuckDB and pyarrow read the result."""
    var r = ParquetReader.open(
        String("tests/fixtures/variant/", name, ".parquet")
    )
    var t = r.read_table()
    var w = ParquetWriter(WriterOptions())
    for b in t.batches:
        w.write_batch(b.arena, b.roots)
    var bytes = w^.finish()
    var out = String("build/written-variant/", name, ".parquet")
    write_bytes(out, Span(bytes))
    print(out, len(bytes), "bytes")


def variant_from_builder() raises:
    """JSON text in one column and the Variant our builder made of it in the
    next, so a reader can check one against the other."""
    var rows: List[String] = [
        '{"b": [1, 2.5, "x", -300, 70000, 5000000000], "a": null}',
        "[]",
        '"short"',
        "-9223372036854775808",
        "1e300",
        '{"nested": {"deeper": {"deepest": [[], [{}]]}}}',
        '"\\u00e9\\ud83d\\ude00 \\" \\\\ \\n"',
        "false",
        "null",
        '{"k1": 1, "k0": 0, "K": -1, "": "empty key"}',
    ]
    var src = ArrayData(ArrowType(AT_UTF8), String("src"))
    src.nullable = False
    src.offsets.append(0)
    var b = VariantColumnBuilder()
    for row in rows:
        src.values.extend(row.as_bytes())
        src.offsets.append(Int32(len(src.values)))
        src.length += 1
        b.append_json(row)
    var arena = ArrayArena()
    var s = arena.add(src^)
    var v = b^.finish(arena, "v")
    var w = ParquetWriter(WriterOptions())
    w.write_batch(arena, [s, v])
    var bytes = w^.finish()
    var out = String("build/written-variant/builder.parquet")
    write_bytes(out, Span(bytes))
    print(out, len(bytes), "bytes")


def main() raises:
    variant_round_trip("duckdb_unshredded")
    variant_round_trip("duckdb_shredded")
    variant_from_builder()
    for name in core_fixtures():
        var snappy = WriterOptions()
        round_trip(name, snappy^, "")
    # A second pass with the other knobs, on a few representative fixtures.
    var names: List[String] = [
        String("primitives"),
        String("nested"),
        String("logical"),
    ]
    for name in names:
        var plain = WriterOptions()
        plain.use_dictionary = False
        plain.codec = CompressionCodec.UNCOMPRESSED.value
        round_trip(name, plain^, "-plain")
        var gz = WriterOptions()
        gz.codec = CompressionCodec.GZIP.value
        gz.row_group_size = 4
        gz.data_page_size = 32
        round_trip(name, gz^, "-gzip")
