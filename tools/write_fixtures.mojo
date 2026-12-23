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
    AT_BINARY,
    AT_BOOL,
    AT_DATE32,
    AT_DECIMAL128,
    AT_FIXED_SIZE_BINARY,
    AT_FLOAT32,
    AT_FLOAT64,
    AT_INT16,
    AT_INT64,
    AT_INT8,
    AT_TIME64,
    AT_TIMESTAMP,
    AT_UTF8,
    TU_MICRO,
    TU_NANO,
    ArrayArena,
    ArrayData,
    ArrowType,
    BloomFilterOptions,
    ParquetReader,
    ParquetWriter,
    WriterOptions,
)
from parquet.variant import (
    VariantBuilder,
    encode_binary,
    encode_bool,
    encode_date,
    encode_decimal,
    encode_double,
    encode_float,
    encode_int,
    encode_string,
    encode_time,
    encode_timestamp,
    encode_uuid,
)
from parquet.variant_arrow import VariantColumnBuilder
from parquet.variant_shred import VariantShredding, shred_variant
from thrift import CompressionCodec, Type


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


def bloom_round_trip(name: StringSpan, dictionary: Bool) raises:
    """A fixture in one row group with a bloom filter on every column that can
    have one, for `tools/verify_bloom.py` to probe with DuckDB and to compare
    with pyarrow's own filters."""
    var r = ParquetReader.open(String("tests/fixtures/", name, ".parquet"))
    var opts = WriterOptions()
    opts.use_dictionary = dictionary
    for leaf in r.schema.leaves:
        if leaf.physical != Type.BOOLEAN.value:
            opts.bloom_filters.append(BloomFilterOptions(leaf.dotted()))
    round_trip(name, opts^, "-bloom" if dictionary else "-bloomplain")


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


def _prim(id: Int) raises -> VariantShredding:
    return VariantShredding.primitive(ArrowType(id))


def _ids(mut arena: ArrayArena, n: Int) -> Int:
    var a = ArrayData(ArrowType(AT_INT64), String("id"))
    a.nullable = False
    for i in range(n):
        var u = UInt64(i)
        for k in range(8):
            a.values.append(UInt8((u >> UInt64(8 * k)) & 0xFF))
    a.length = n
    return arena.add(a^)


def _write_pair(
    arena: ArrayArena,
    plain: List[Int],
    shredded: List[Int],
    name: StringSpan,
) raises:
    """The same rows twice: `<name>_plain.parquet` unshredded and
    `<name>.parquet` shredded, so a reader can be held to reading both the
    same."""
    var w = ParquetWriter(WriterOptions())
    w.write_batch(arena, plain)
    var bytes = w^.finish()
    var out = String("build/written-variant/", name, "_plain.parquet")
    write_bytes(out, Span(bytes))
    print(out, len(bytes), "bytes")
    var w2 = ParquetWriter(WriterOptions())
    w2.write_batch(arena, shredded)
    var bytes2 = w2^.finish()
    var out2 = String("build/written-variant/", name, ".parquet")
    write_bytes(out2, Span(bytes2))
    print(out2, len(bytes2), "bytes")


def variant_shredded_objects() raises:
    """JSON rows shredded as `a: int8, b: string, c: {x: double, y:
    string}, t: [string]` — fields missing, mistyped, null and extra,
    nested objects, arrays with odd elements, and non-objects."""
    var rows: List[String] = [
        '{"a":1,"b":"x","c":{"x":1.5,"y":"q"},"t":["p","q"]}',
        '{"a":2,"b":"y","z":true}',
        '{"a":"not int","b":7,"c":{"x":"nope","w":1},"t":"not an array"}',
        '{"a":null,"b":null}',
        '{"t":["s",null,5,{"k":1},["n"]]}',
        '{"c":[1,2],"t":[]}',
        "{}",
        '"a string"',
        "[1,2]",
        "null",
        "",
        '{"a":300,"c":{}}',
        '{"c":{"x":2.5,"y":"r","w":{"deep":[1]}},"t":["only"]}',
    ]
    var src = ArrayData(ArrowType(AT_UTF8), String("src"))
    src.nullable = True
    src.offsets.append(0)
    var b = VariantColumnBuilder()
    for row in rows:
        src.values.extend(row.as_bytes())
        src.offsets.append(Int32(len(src.values)))
        src.length += 1
        if row.byte_length() == 0:
            b.append_null()
        else:
            b.append_json(row)
    var arena = ArrayArena()
    var id = _ids(arena, len(rows))
    var s = arena.add(src^)
    var v = b^.finish(arena, "v")
    var c = VariantShredding.object(
        ["x", "y"], [_prim(AT_FLOAT64), _prim(AT_UTF8)]
    )
    var shape = VariantShredding.object(
        ["a", "b", "c", "t"],
        [
            _prim(AT_INT8),
            _prim(AT_UTF8),
            c^,
            VariantShredding.array(_prim(AT_UTF8)),
        ],
    )
    var sv = shred_variant(arena, v, shape)
    _write_pair(arena, [id, s, v], [id, s, sv], "shredded_objects")


def variant_shredded_types() raises:
    """One column per shreddable primitive type, each shredded as that
    type: a value of it, a value of another type, a null row."""
    var meta = VariantBuilder().metadata()
    var values = List[List[UInt8]]()
    var types = List[ArrowType]()
    var v = List[UInt8]()
    encode_bool(v, True)
    values.append(v^)
    types.append(ArrowType(AT_BOOL))
    v = List[UInt8]()
    encode_int(v, -20000)
    values.append(v^)
    types.append(ArrowType(AT_INT16))
    v = List[UInt8]()
    encode_int(v, 1 << 40)
    values.append(v^)
    types.append(ArrowType(AT_INT64))
    v = List[UInt8]()
    encode_float(v, 0.25)
    values.append(v^)
    types.append(ArrowType(AT_FLOAT32))
    v = List[UInt8]()
    encode_double(v, -1.5e300)
    values.append(v^)
    types.append(ArrowType(AT_FLOAT64))
    v = List[UInt8]()
    encode_decimal(v, Int128(-12345678901234567890), 2, 20)
    values.append(v^)
    var dt = ArrowType(AT_DECIMAL128)
    dt.precision = 20
    dt.scale = 2
    types.append(dt^)
    v = List[UInt8]()
    encode_date(v, Int32(20000))
    values.append(v^)
    types.append(ArrowType(AT_DATE32))
    v = List[UInt8]()
    encode_time(v, 45296789012)
    values.append(v^)
    var tt = ArrowType(AT_TIME64)
    tt.unit = TU_MICRO
    types.append(tt^)
    for nanos in range(2):
        for utc in range(2):
            v = List[UInt8]()
            var t = Int64(1729794114937123)
            if nanos == 1:
                t = t * 1000 + 456
            encode_timestamp(v, t, utc == 1, nanos == 1)
            values.append(v^)
            var ts = ArrowType(AT_TIMESTAMP)
            ts.unit = TU_NANO if nanos == 1 else TU_MICRO
            ts.tz = String("UTC") if utc == 1 else String("")
            types.append(ts^)
    v = List[UInt8]()
    var raw: List[UInt8] = [0, 1, 2, 255]
    encode_binary(v, Span(raw))
    values.append(v^)
    types.append(ArrowType(AT_BINARY))
    v = List[UInt8]()
    var long = String("long string ") * 8
    encode_string(v, long.as_bytes())
    values.append(v^)
    types.append(ArrowType(AT_UTF8))
    v = List[UInt8]()
    var uuid = List[UInt8]()
    for k in range(16):
        uuid.append(UInt8(k * 16 + k))
    encode_uuid(v, Span(uuid))
    values.append(v^)
    var ut = ArrowType(AT_FIXED_SIZE_BINARY)
    ut.byte_width = 16
    ut.extension = String("arrow.uuid")
    types.append(ut^)

    var arena = ArrayArena()
    var plain = List[Int]()
    var shredded = List[Int]()
    var id = _ids(arena, 3)
    plain.append(id)
    shredded.append(id)
    for c in range(len(values)):
        var other = List[UInt8]()
        if types[c].id == AT_UTF8:
            encode_int(other, 7)
        else:
            encode_string(other, StringSpan("other").as_bytes())
        var b = VariantColumnBuilder()
        b.append(Span(meta), Span(values[c]))
        b.append(Span(meta), Span(other))
        b.append_null()
        var col = b^.finish(arena, String("t", c))
        plain.append(col)
        shredded.append(
            shred_variant(arena, col, VariantShredding.primitive(types[c].copy()))
        )
    _write_pair(arena, plain, shredded, "shredded_types")


def variant_shredded_decimals() raises:
    """Variant columns shredded as `decimal(P, 2)` for P = 9 (INT32), 18
    (INT64), 38 and 5, each holding the same decimal4, decimal8 and decimal16
    values — some too wide for a column, two of scale 3 — then a string and a
    null row."""
    var big = Int128(100000000000000000000)  # 10^20
    var rows: List[Tuple[Int128, Int, Int]] = [
        (Int128(123), 2, 0),
        (Int128(-999999999), 2, 0),
        (Int128(1000000000), 2, 0),
        (Int128(-999999999999999999), 2, 0),
        (Int128(125), 2, 20),
        (Int128(1000000000000000000), 2, 20),
        (big + 1, 2, 0),
        (Int128(1234), 3, 0),
        (Int128(1234), 3, 20),
        (Int128(0), 2, 10),
    ]
    var meta = VariantBuilder().metadata()
    var arena = ArrayArena()
    var plain = List[Int]()
    var shredded = List[Int]()
    var id = _ids(arena, len(rows) + 2)
    plain.append(id)
    shredded.append(id)
    var precisions: List[Int] = [9, 18, 38, 5]
    for p in precisions:
        var b = VariantColumnBuilder()
        for row in rows:
            var v = List[UInt8]()
            encode_decimal(v, row[0], row[1], row[2])
            b.append(Span(meta), Span(v))
        var other = List[UInt8]()
        encode_string(other, StringSpan("1.23").as_bytes())
        b.append(Span(meta), Span(other))
        b.append_null()
        var col = b^.finish(arena, String("d", p))
        plain.append(col)
        var t = ArrowType(AT_DECIMAL128)
        t.precision = p
        t.scale = 2
        shredded.append(
            shred_variant(arena, col, VariantShredding.primitive(t^))
        )
    _write_pair(arena, plain, shredded, "shredded_decimals")


def main() raises:
    variant_round_trip("duckdb_unshredded")
    variant_round_trip("duckdb_shredded")
    variant_from_builder()
    variant_shredded_objects()
    variant_shredded_types()
    variant_shredded_decimals()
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
    # Decimals of precision up to 18 as INT32 and INT64.
    var decimal_fixtures: List[String] = [
        String("logical"),
        String("decimal_int"),
    ]
    for name in decimal_fixtures:
        var as_int = WriterOptions()
        as_int.store_decimal_as_integer = True
        round_trip(name, as_int^, "-decint")
    # Bloom filters, over dictionary and PLAIN chunks.
    var bloom_fixtures: List[String] = [
        String("primitives"),
        String("logical"),
        String("extension"),
        String("nested"),
        String("bloom"),
        String("big"),
    ]
    for name in bloom_fixtures:
        bloom_round_trip(name, True)
        bloom_round_trip(name, False)
