"""Variant oracles: the Apache parquet-testing cases and the DuckDB fixtures.

* `tests/fixtures/parquet-testing/variant/` — one `metadata`/`value` pair per
  case and `data_dictionary.json` with the value each one holds. The binary
  decoder has to agree with the dictionary.
* `tests/fixtures/parquet-testing/shredded_variant/` — Parquet files with
  shredded Variant columns, each row with the unshredded `metadata ++ value`
  it must come out as, and `cases.json` tying them together. The reader's
  unshredding has to produce exactly those bytes.
* `tests/fixtures/variant/duckdb_*.parquet` — the same rows written by DuckDB
  shredded and unshredded, and `duckdb.expected.json`, what DuckDB reads back.

The two JSON index files are read with `variant_from_json` and walked with
`Variant.get`: the JSON parser is the one piece of this module's own code the
oracle passes through, and a mistake in it shows up as a case not found or a
value that does not match, never as a silent pass.
"""

from parquet import ParquetReader
from parquet.variant import (
    VT_FLOAT,
    VT_STRING,
    Variant,
    variant_from_json,
    validate_variant,
)
from parquet.variant_arrow import variant_bytes_at
from std.testing import assert_equal, assert_true

comptime PT_VARIANT = "tests/fixtures/parquet-testing/variant/"
comptime PT_SHREDDED = "tests/fixtures/parquet-testing/shredded_variant/"
comptime DUCKDB = "tests/fixtures/variant/"


def read_file(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def json_file(path: String) raises -> Tuple[List[UInt8], List[UInt8]]:
    """A JSON file as `(metadata, value)`. A trailing comma before the last
    closing brace — which `data_dictionary.json` has — is dropped first."""
    var b = read_file(path)
    var end = len(b) - 1
    while end > 0 and (b[end] == 0x0A or b[end] == 0x20 or b[end] == 0x0D):
        end -= 1
    var k = end - 1
    while k > 0 and (b[k] == 0x0A or b[k] == 0x20 or b[k] == 0x0D):
        k -= 1
    if b[k] == UInt8(ord(",")):
        b[k] = 0x20
    return variant_from_json(StringSpan(unsafe_from_utf8=Span(b)))


def _case_list() -> List[Tuple[String, String]]:
    """Every case in parquet-testing `variant/`, with its Variant type."""
    var out = List[Tuple[String, String]]()
    out.append(("array_empty", "array"))
    out.append(("array_nested", "array"))
    out.append(("array_primitive", "array"))
    out.append(("long_string", "string"))
    out.append(("object_empty", "object"))
    out.append(("object_nested", "object"))
    out.append(("object_primitive", "object"))
    out.append(("object_wide_field_ids", "object"))
    out.append(("object_wide_offsets", "object"))
    out.append(("primitive_binary", "binary"))
    out.append(("primitive_boolean_false", "boolean"))
    out.append(("primitive_boolean_true", "boolean"))
    out.append(("primitive_date", "date"))
    out.append(("primitive_decimal16", "decimal16"))
    out.append(("primitive_decimal4", "decimal4"))
    out.append(("primitive_decimal8", "decimal8"))
    out.append(("primitive_double", "double"))
    out.append(("primitive_float", "float"))
    out.append(("primitive_int16", "int16"))
    out.append(("primitive_int32", "int32"))
    out.append(("primitive_int64", "int64"))
    out.append(("primitive_int8", "int8"))
    out.append(("primitive_null", "null"))
    out.append(("primitive_string", "string"))
    out.append(("primitive_time", "time"))
    out.append(("primitive_timestamp", "timestamp"))
    out.append(("primitive_timestamp_nanos", "timestamp_nanos"))
    out.append(("primitive_timestampntz", "timestamp_ntz"))
    out.append(("primitive_timestampntz_nanos", "timestamp_ntz_nanos"))
    out.append(("primitive_uuid", "uuid"))
    out.append(("short_string", "string"))
    return out^


def case_bytes(name: StringSpan) raises -> Tuple[List[UInt8], List[UInt8]]:
    return (
        read_file(String(PT_VARIANT, name, ".metadata")),
        read_file(String(PT_VARIANT, name, ".value")),
    )


def check_parquet_testing_variants() raises -> Int:
    """Decode every `variant/` case and compare it with the dictionary.

    Where the dictionary's JSON is lossy or in another notation, the value it
    gives is restated in ours, with the reason:

    * `primitive_float` — Spark printed the float widened to a double,
      1234567940.0; as a float that is 1234567936, which renders 1234568000.0.
    * `primitive_decimal8` — 12345678.9; the value has scale 2, 12345678.90.
    * `primitive_decimal16` — printed as a double, 1.2345678912345678e+16;
      the exact decimal is 12345678912345678.90 (scale 2).
    * `primitive_time` — "12:33:54:123456" (a colon for the dot).
    * `primitive_timestamp` — "2025-04-16 12:34:56.78-04:00" is 16:34:56.78
      UTC.
    * `primitive_timestampntz` — "2025-04-16 12:34:56.78", 6 digits in ours.
    * `long_string` — not in the dictionary; it must be a long (not short)
      string, checked by its header and its first words.
    """
    var dict_enc = json_file(String(PT_VARIANT, "data_dictionary.json"))
    var dictionary = Variant(Span(dict_enc[0]), Span(dict_enc[1]))
    var checked = 0
    for entry in _case_list():
        var name = entry[0]
        var enc = case_bytes(name)
        validate_variant(Span(enc[0]), Span(enc[1]))
        var v = Variant(Span(enc[0]), Span(enc[1]))
        assert_equal(v.type_name(), entry[1], name)
        var ours = v.to_json()
        if name == "long_string":
            assert_equal(v.basic_type(), 0, "a long string is a primitive")
            assert_equal(v.type_id(), VT_STRING)
            assert_true(
                v.as_string().startswith("This string is for sure"), name
            )
            checked += 1
            continue
        var want = dictionary.field(name)
        assert_true(Bool(want), String(name, " is not in the dictionary"))
        var expected = want.value().to_json()
        if name == "primitive_float":
            assert_equal(v.type_id(), VT_FLOAT)
            assert_equal(v.as_float(), Float32(1234567940.0))
            expected = "1234568000.0"
        elif name == "primitive_decimal16":
            var approx = Float64(v.decimal_unscaled()) / 100.0
            var stated = want.value().as_double()
            assert_true(abs(approx - stated) <= stated * 1e-15, name)
            expected = "12345678912345678.90"
        elif name == "primitive_decimal8":
            assert_equal(expected, "12345678.9")
            assert_equal(v.decimal_scale(), 2)
            expected = "12345678.90"
        elif name == "primitive_time":
            assert_equal(expected, '"12:33:54:123456"')
            expected = '"12:33:54.123456"'
        elif name == "primitive_timestamp":
            assert_equal(expected, '"2025-04-16 12:34:56.78-04:00"')
            expected = '"2025-04-16T16:34:56.780000+00:00"'
        elif name == "primitive_timestampntz":
            assert_equal(expected, '"2025-04-16 12:34:56.78"')
            expected = '"2025-04-16T12:34:56.780000"'
        assert_equal(ours, expected, name)
        checked += 1
    return checked


def _is_invalid_case(c: Variant) raises -> Bool:
    """parquet-testing marks a few files as breaking the spec, where a reader
    may either fail or return the shredded value."""
    var notes = c.get("notes")
    if not notes:
        return False
    return "not valid" in notes.value().as_string()


def check_shredded_cases() raises -> Tuple[Int, Int, Int]:
    """Read every `shredded_variant/` case; return how many matched the
    expected bytes, how many expected errors were raised, and how many
    spec-breaking files were refused (which parquet-testing allows)."""
    var enc = json_file(String(PT_SHREDDED, "cases.json"))
    var cases = Variant(Span(enc[0]), Span(enc[1]))
    var matched = 0
    var refused = 0
    var invalid_refused = 0
    for i in range(cases.num_elements()):
        var c = cases.element(i)
        var number = c.get("case_number").value().as_int()
        var label = String("shredded case ", number)
        var pf = c.get("parquet_file")
        if not pf:
            continue  # a number with no files: skipped upstream
        var path = String(PT_SHREDDED, pf.value().as_string())
        var error = c.get("error_message")
        var files = List[String]()
        var single = c.get("variant_file")
        if single:
            files.append(single.value().as_string())
        var many = c.get("variant_files")
        if many:
            ref m = many.value()
            for k in range(m.num_elements()):
                var e = m.element(k)
                files.append(String() if e.is_null() else e.as_string())
        var lenient = _is_invalid_case(c)
        var failure = String()
        var batch_rows = 0
        var mismatches = 0
        try:
            var r = ParquetReader.open(path)
            var t = r.read_table()
            ref b = t.batches[0]
            var node = -1
            for k in range(len(b.roots)):
                if b.arena.nodes[b.roots[k]].name == "var":
                    node = b.roots[k]
            assert_true(node >= 0, String(label, ": no 'var' column"))
            batch_rows = b.arena.nodes[node].length
            for k in range(len(files)):
                var got = variant_bytes_at(b.arena, node, k)
                if files[k] == "":
                    if got:
                        mismatches += 1
                    continue
                if not got:
                    mismatches += 1
                    continue
                ref pair = got.value()
                var joined = pair[0].copy()
                joined.extend(Span(pair[1]))
                if joined != read_file(String(PT_SHREDDED, files[k])):
                    mismatches += 1
        except e:
            failure = String(e)
        if error:
            assert_true(
                failure != "",
                String(
                    label,
                    " should fail (",
                    error.value().as_string(),
                    ") but read",
                ),
            )
            refused += 1
            continue
        if failure != "":
            assert_true(lenient, String(label, " failed: ", failure))
            invalid_refused += 1
            continue
        assert_equal(batch_rows, len(files), label)
        assert_equal(mismatches, 0, String(label, ": rows differ"))
        matched += 1
    return (matched, refused, invalid_refused)


def _duckdb_type_name(t: String) raises -> String:
    """Our `type_name()` for one of DuckDB's `variant_typeof` names."""
    if t == "BOOL_TRUE" or t == "BOOL_FALSE":
        return "boolean"
    if t == "INT8" or t == "INT16" or t == "INT32" or t == "INT64":
        return t.lower()
    if t == "DOUBLE":
        return "double"
    if t == "FLOAT":
        return "float"
    if t.startswith("DECIMAL("):
        var p = atol(t.removeprefix("DECIMAL(").split(",")[0])
        if p <= 9:
            return "decimal4"
        if p <= 18:
            return "decimal8"
        return "decimal16"
    if t == "DATE":
        return "date"
    if t == "TIMESTAMP_MICROS":
        return "timestamp_ntz"
    if t == "TIMESTAMP_MICROS_TZ":
        return "timestamp"
    if t == "TIME_MICROS":
        return "time"
    if t == "BLOB":
        return "binary"
    if t == "UUID":
        return "uuid"
    if t == "VARCHAR":
        return "string"
    if t.startswith("OBJECT("):
        return "object"
    if t.startswith("ARRAY("):
        return "array"
    return t


def _duckdb_json(t: String, json: String) raises -> String:
    """DuckDB's JSON for a value, restated in ours where the two notations
    differ: timestamps (DuckDB writes a space and drops trailing zeros) and
    binary (DuckDB writes `\\xNN` escapes, we write base64)."""
    if t == "TIMESTAMP_MICROS":
        assert_equal(json, '"2025-04-16 12:34:56.78"')
        return '"2025-04-16T12:34:56.780000"'
    if t == "TIMESTAMP_MICROS_TZ":
        assert_equal(json, '"2025-04-16 12:34:56.78+00"')
        return '"2025-04-16T12:34:56.780000+00:00"'
    if t == "BLOB":
        assert_equal(json, '"\\\\x01\\\\xFF\\\\x00"')
        return '"Af8A"'  # base64 of 01 ff 00
    return json


def check_duckdb_fixture(name: StringSpan) raises -> Int:
    """Read one DuckDB fixture; every row of every column must have the type
    and the JSON DuckDB reads. Returns the values compared."""
    var enc = json_file(String(DUCKDB, "duckdb.expected.json"))
    var expected = Variant(Span(enc[0]), Span(enc[1]))
    var r = ParquetReader.open(String(DUCKDB, name, ".parquet"))
    var t = r.read_table()
    var checked = 0
    var columns = expected.get("columns").value().copy()
    for ci in range(columns.num_elements()):
        var col = columns.element(ci).as_string()
        var want = expected.get(String("rows.", col)).value().copy()
        var row0 = 0
        for bi in range(len(t.batches)):
            ref b = t.batches[bi]
            var node = -1
            for k in range(len(b.roots)):
                if b.arena.nodes[b.roots[k]].name == col:
                    node = b.roots[k]
            assert_true(node >= 0, String(name, ": no column ", col))
            for row in range(b.arena.nodes[node].length):
                var label = String(name, ".", col, "[", row0 + row, "]")
                var w = want.element(row0 + row)
                var got = variant_bytes_at(b.arena, node, row)
                if w.is_null():
                    # DuckDB reads SQL NULL and a Variant null alike as NULL.
                    if got:
                        ref pair = got.value()
                        assert_true(
                            Variant(Span(pair[0]), Span(pair[1])).is_null(),
                            label,
                        )
                    checked += 1
                    continue
                assert_true(Bool(got), String(label, " is null"))
                ref pair = got.value()
                validate_variant(Span(pair[0]), Span(pair[1]))
                var v = Variant(Span(pair[0]), Span(pair[1]))
                var dtype = w.element(0).as_string()
                assert_equal(v.type_name(), _duckdb_type_name(dtype), label)
                var djson = _duckdb_json(dtype, w.element(1).as_string())
                var ours = v.to_json()
                if ours != djson:
                    # Same value, other spelling (a double's exponent, say):
                    # put DuckDB's JSON through our parser and renderer.
                    var re = variant_from_json(djson)
                    assert_equal(
                        ours,
                        Variant(Span(re[0]), Span(re[1])).to_json(),
                        label,
                    )
                checked += 1
            row0 += b.arena.nodes[node].length
        assert_equal(row0, want.num_elements(), String(name, ".", col))
    return checked
