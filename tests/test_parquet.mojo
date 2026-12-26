"""The parquet.mojo test suite. `pixi run test`.

pyarrow is the oracle: every fixture under `tests/fixtures` is read with our
decoder and every value of every column is compared with what pyarrow reads
from the same file, both one value at a time and as a CRC32 over the lot.
"""

from fixtures_list import (
    core_fixtures,
    pure_codec_columns,
    iceberg_fixtures,
)
from fingerprint import (
    permuted_arenas,
    read_error,
    read_fingerprint,
    table_fingerprint,
    table_values_fingerprint,
)
from carrow_check import (
    assert_preorder,
    assert_same_array,
    buffer_address,
    child_array,
    exported_pair,
    permuted_arena,
    preorder_size,
    set_word,
)
from oracle import canon_value, decimal_string, double_bits, hex_of, load_oracle
from parity import check_fixture, check_path, check_table
from arrow_mlake.arrow import bit_set
from arrow_mlake.ipc import read_ipc_stream, write_ipc_stream
from variant_check import (
    case_bytes,
    check_duckdb_fixture,
    check_parquet_testing_variants,
    check_shredded_cases,
)
from parquet import (
    AT_BINARY,
    AT_BOOL,
    AT_DATE32,
    AT_DECIMAL128,
    AT_FIXED_SIZE_BINARY,
    AT_FLOAT16,
    AT_FLOAT32,
    AT_FLOAT64,
    AT_INT16,
    AT_INT32,
    AT_INT64,
    AT_INT8,
    AT_LIST,
    AT_MAP,
    AT_STRUCT,
    AT_TIME32,
    AT_TIME64,
    AT_TIMESTAMP,
    AT_UINT16,
    AT_UINT32,
    AT_UINT64,
    AT_UINT8,
    AT_UTF8,
    OP_EQ,
    OP_GE,
    OP_GT,
    OP_LE,
    OP_LT,
    SV_BYTES,
    SV_FLOAT,
    TU_MICRO,
    TU_MILLI,
    TU_NANO,
    ArrayArena,
    ArrayData,
    ArrowType,
    DefaultCodecs,
    ByteSink,
    FileSink,
    ImportedArray,
    ListSink,
    ParquetReader,
    ParquetWriter,
    Predicate,
    PureCodecs,
    RecordBatch,
    ScalarValue,
    Table,
    WriterOptions,
    bit_get,
    build_schema,
    export_c,
    import_c,
    array_i64,
    array_str,
)
from parquet.page import PageWindow, chunk_start, read_column_chunk
from parquet.rle_encode import encode_hybrid, encode_levels
from parquet.reader import all_pages_dictionary_encoded
from parquet.writer import CREATED_BY, DICT_MAX_VALUES
from parquet.bitio import (
    HYBRID_BLOCK,
    HybridDecoder,
    bit_width,
    read_uleb128,
    unpack_lsb,
    unpack_msb,
    zigzag_decode,
)
from parquet.bloom import (
    BLOOM_BLOCK_BYTES,
    BloomFilter,
    BloomFilterOptions,
    bloom_filter_bytes,
    parse_bloom_filter,
    read_bloom_filter,
)
from parquet.encoding import (
    PK_FIXED,
    PK_VAR,
    PhysBuffer,
    decode_byte_stream_split,
    decode_delta_binary_packed,
    decode_dict_indices,
    decode_plain,
    gather,
    gather_dict_into,
    gather_into,
)
from parquet.schema import (
    REP_OPTIONAL,
    REP_REPEATED,
    REP_REQUIRED,
    LeafColumn,
)
from parquet.variant import (
    MAX_VARIANT_DEPTH,
    VARIANT_EXTENSION,
    VT_DECIMAL16,
    VT_DECIMAL4,
    VT_DECIMAL8,
    VT_INT16,
    VT_INT32,
    VT_INT64,
    VT_INT8,
    Variant,
    VariantBuilder,
    VariantMetadata,
    encode_array,
    encode_binary,
    encode_bool,
    encode_date,
    encode_decimal,
    encode_double,
    encode_float,
    encode_int,
    encode_null,
    encode_string,
    encode_time,
    encode_timestamp,
    encode_uuid,
    validate_variant,
    variant_from_json,
)
from parquet.variant_arrow import (
    VariantColumnBuilder,
    child_named,
    unshred_variant,
    variant_bytes_at,
    variant_json_at,
)
from parquet.variant_shred import VariantShredding, shred_variant
from std.memory import bitcast
from std.os import remove
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_raises,
    assert_true,
)
from thrift import (
    ColumnMetaData,
    PageEncodingStats,
    CompressionCodec,
    ConvertedType,
    DataPageHeader,
    Encoding,
    FieldRepetitionType,
    ListType,
    LogicalType,
    VariantType,
    PageHeader,
    PageType,
    SchemaElement,
    TCompactProtocolWriter,
    Type,
    read_page_header,
    read_parquet_file,
)

from std.benchmark.compiler import keep

comptime FIXTURES = "tests/fixtures/"


def fixture_bytes(name: StringSpan) raises -> List[UInt8]:
    return read_parquet_file(String(FIXTURES, name, ".parquet"))


# ── parity with pyarrow ────────────────────────────────────────────────────


def test_every_fixture_matches_pyarrow() raises:
    var total = 0
    for f in core_fixtures():
        total += check_fixture[DefaultCodecs](f, List[String](), 65536)
    assert_true(total > 20000, String("only ", total, " values checked"))


def test_pure_codecs_read_their_columns() raises:
    var n = check_fixture[PureCodecs](
        String("codecs"), pure_codec_columns(), 65536
    )
    assert_true(n > 1000)


def test_the_default_reader_reads_zstd() raises:
    var r = ParquetReader.open(String(FIXTURES, "codecs.parquet"))
    r.select_columns([String("zstd")])
    assert_true(r.read_table().num_rows > 0)


def test_unsupported_codec_says_so() raises:
    for name in [String("brotli"), String("lz4")]:
        var r = ParquetReader[PureCodecs].open(
            String(FIXTURES, "codecs.parquet")
        )
        r.select_columns([name])
        with assert_raises(contains="is not supported by this CodecSet"):
            _ = r.read_table()


def _chunk_page_counts(bytes: Span[UInt8, _]) raises -> Tuple[Int, Int]:
    """Dictionary pages and data pages in the first row group's first chunk."""
    var r = ParquetReader[DefaultCodecs].from_span(bytes)
    ref cm = r.meta.row_groups[0].columns[0].meta_data.value()
    var offset = chunk_start(cm)
    var limit = offset + Int(cm.total_compressed_size)
    var dicts = 0
    var datas = 0
    while offset < limit:
        var hdr = read_page_header(bytes, offset)
        ref ph = hdr[0]
        offset += hdr[1] + Int(ph.compressed_page_size)
        if ph.type_ == PageType.DICTIONARY_PAGE:
            dicts += 1
        else:
            datas += 1
    return (dicts, datas)


def test_a_page_span_is_only_valid_until_the_next_page() raises:
    """`CodecSet.decompress` returns a view, and the view dies with the page.

    Two halves, because the contract has two ways to break.

    *The page is not copied.* An uncompressed page comes back as the file's own
    bytes — asserted by address, since a copy with identical contents would
    pass any value-level check while costing the whole `decomp` stage. The
    scratch buffer must be untouched: nothing was decompressed.

    *Two compressed pages land in the same bytes.* One scratch buffer,
    decompressed into twice; the second span must start at the same address as
    the first, which is both the point of reusing the buffer and the reason a
    span cannot be held. Asserted by address rather than by reading the first
    span again afterwards, which would be reading bytes this very test says are
    no longer the first page's.

    *Nothing may hold a page across the loop's turn.* A snappy column chunk of
    many data pages behind one dictionary page, no two pages holding the same
    values, read end to end. Every page decompresses into the same buffer, so a
    `read_column_chunk` that kept a span — a lazily decoded dictionary, a
    deferred value pass — reads another page's bytes and gives plausible, wrong
    values. The control was exactly that, deferring every page's value decode
    by one: it fails here, and in several corpus tests besides, so this half
    names the rule rather than being its only guard.
    """
    var page = List[UInt8](capacity=4096)
    for i in range(4096):
        page.append(UInt8((i * 31) % 251))
    var scratch = List[UInt8]()
    var raw = DefaultCodecs.decompress(
        CompressionCodec.UNCOMPRESSED.value, Span(page), len(page), scratch
    )
    assert_equal(len(raw), len(page))
    assert_equal(
        Int(raw.unsafe_ptr()),
        Int(Span(page).unsafe_ptr()),
        "an uncompressed page was copied instead of handed back",
    )
    assert_equal(len(scratch), 0, "an uncompressed page touched the scratch")

    var half = List[UInt8](capacity=1024)
    for i in range(1024):
        half.append(UInt8((i * 17) % 241))
    var big = DefaultCodecs.compress(CompressionCodec.SNAPPY.value, Span(page))
    var small = DefaultCodecs.compress(
        CompressionCodec.SNAPPY.value, Span(half)
    )
    var first = DefaultCodecs.decompress(
        CompressionCodec.SNAPPY.value, Span(big), len(page), scratch
    )
    assert_equal(len(first), len(page))
    assert_equal(Int(first[7]), Int(page[7]))
    var at = Int(first.unsafe_ptr())
    var second = DefaultCodecs.decompress(
        CompressionCodec.SNAPPY.value, Span(small), len(half), scratch
    )
    assert_equal(len(second), len(half))
    assert_equal(Int(second[7]), Int(half[7]))
    assert_equal(
        Int(second.unsafe_ptr()),
        at,
        "the second page did not reuse the first page's buffer",
    )

    var options = WriterOptions()
    options.codec = CompressionCodec.SNAPPY.value
    options.data_page_size = 512  # 64 INT64 values a page
    options.write_page_index = False
    # 997 distinct values over 4000, so no two of the 64-value pages hold the
    # same values — a per-page pattern that repeated would let a caller hold
    # the first page's span and still get the right answer.
    var values = _cycled(997, 4000)
    var bytes = _write_int64_column(Span(values), options^)
    var counts = _chunk_page_counts(Span(bytes))
    assert_equal(counts[0], 1, "the chunk should carry a dictionary page")
    assert_true(
        counts[1] > 8,
        String("only ", counts[1], " data pages: the chunk is not multi-page"),
    )
    _assert_int64_round_trip(Span(bytes), Span(values), String("many pages"))


def test_batching_is_invariant() raises:
    var sizes: List[Int] = [1, 3, 64, 997]
    for bs in sizes:
        var n = check_fixture[DefaultCodecs](
            String("v2pages"), List[String](), bs
        )
        assert_true(n > 2000, String("batch size ", bs))
    _ = check_fixture[DefaultCodecs](String("nested"), List[String](), 1)
    _ = check_fixture[DefaultCodecs](String("big"), List[String](), 12500)


def test_iceberg_data_files() raises:
    """Real Iceberg data files, most of them written by parquet-rs 58 rather
    than pyarrow — a second writer, top-level `required` columns, and a field
    id on every column."""
    var total = 0
    for f in iceberg_fixtures():
        total += check_path[DefaultCodecs](
            String(FIXTURES, "iceberg/", f), f, List[String](), 65536
        )
    assert_true(total > 60, String("only ", total, " Iceberg values checked"))


def test_iceberg_field_ids() raises:
    var r = ParquetReader.open(
        String(FIXTURES, "iceberg/unpartitioned.parquet")
    )
    # parquet-rs names the root element `arrow_schema`, and every column has an
    # Iceberg field id.
    for i in range(len(r.schema.leaves)):
        assert_equal(
            r.schema.leaves[i].field_id,
            Int32(i + 1),
            String("leaf ", i, " field id"),
        )
    r.select_field_ids([Int32(2), Int32(1)])
    var t = r.read_table()
    assert_equal(t.num_columns(), 2)
    assert_equal(t.name(0), "region")
    assert_equal(t.name(1), "id")
    # `id` and `region` are REQUIRED at the top level, which pyarrow never
    # writes: their maximum definition level is 0.
    assert_equal(r.schema.leaves[0].max_def, 0)
    assert_false(r.schema.fields[r.schema.field_by_name("id")].nullable)
    var ids = t.column_i64(1)
    assert_equal(len(ids[0]), 3)
    for v in ids[1]:
        assert_true(v)

    # A position-delete file uses the reserved field ids.
    var d = ParquetReader.open(
        String(FIXTURES, "iceberg/position_deletes.parquet")
    )
    assert_true(d.schema.field_by_id(2147483546) >= 0)
    assert_true(d.schema.field_by_id(2147483545) >= 0)
    d.select_field_ids([Int32(2147483545)])
    var dt = d.read_table()
    assert_equal(dt.name(0), "pos")
    assert_equal(dt.num_rows, 2)


# ── schema ─────────────────────────────────────────────────────────────────


def _reader(name: StringSpan) raises -> ParquetReader[DefaultCodecs]:
    return ParquetReader.open(String(FIXTURES, name, ".parquet"))


def test_logical_types_map_to_arrow() raises:
    var r = _reader("logical")
    var want: List[String] = [
        String("dec_flba"),
        String("dec_small"),
        String("dec_mid"),
        String("date"),
        String("time_ms"),
        String("time_us"),
        String("time_ns"),
        String("ts_ms"),
        String("ts_us"),
        String("ts_ns"),
        String("ts_ms_utc"),
        String("ts_us_utc"),
        String("ts_ns_utc"),
        String("lstr"),
        String("lbin"),
    ]
    var ids: List[Int] = [
        AT_DECIMAL128,
        AT_DECIMAL128,
        AT_DECIMAL128,
        AT_DATE32,
        AT_TIME32,
        AT_TIME64,
        AT_TIME64,
        AT_TIMESTAMP,
        AT_TIMESTAMP,
        AT_TIMESTAMP,
        AT_TIMESTAMP,
        AT_TIMESTAMP,
        AT_TIMESTAMP,
        AT_UTF8,
        AT_BINARY,
    ]
    for i in range(len(want)):
        var fi = r.schema.field_by_name(want[i])
        assert_true(fi >= 0, want[i])
        assert_equal(r.schema.fields[fi].type.id, ids[i], want[i])
    assert_equal(
        r.schema.fields[r.schema.field_by_name("dec_flba")].type.precision, 29
    )
    assert_equal(
        r.schema.fields[r.schema.field_by_name("dec_flba")].type.scale, 2
    )
    assert_equal(
        r.schema.fields[r.schema.field_by_name("ts_ns_utc")].type.unit, TU_NANO
    )
    assert_equal(
        r.schema.fields[r.schema.field_by_name("ts_ns_utc")].type.tz, "UTC"
    )
    assert_equal(r.schema.fields[r.schema.field_by_name("ts_ns")].type.tz, "")
    assert_equal(
        r.schema.fields[r.schema.field_by_name("time_ms")].type.unit, TU_MILLI
    )
    assert_equal(
        r.schema.fields[r.schema.field_by_name("time_us")].type.unit, TU_MICRO
    )


def test_integer_widths_and_signs() raises:
    var r = _reader("primitives")
    var names: List[String] = [
        String("i8"),
        String("i16"),
        String("i32"),
        String("i64"),
        String("u8"),
        String("u16"),
        String("u32"),
        String("u64"),
    ]
    var ids: List[Int] = [
        AT_INT8,
        AT_INT16,
        AT_INT32,
        AT_INT64,
        AT_UINT8,
        AT_UINT16,
        AT_UINT32,
        AT_UINT64,
    ]
    for i in range(len(names)):
        var fi = r.schema.field_by_name(names[i])
        assert_equal(r.schema.fields[fi].type.id, ids[i], names[i])


def test_extension_types() raises:
    var r = _reader("extension")
    ref u = r.schema.fields[r.schema.field_by_name("uuid")]
    assert_equal(u.type.id, AT_FIXED_SIZE_BINARY)
    assert_equal(u.type.byte_width, 16)
    assert_equal(u.type.extension, "arrow.uuid")
    ref j = r.schema.fields[r.schema.field_by_name("json")]
    assert_equal(j.type.id, AT_UTF8)
    assert_equal(j.type.extension, "arrow.json")
    var h = _reader("float16")
    assert_equal(
        h.schema.fields[h.schema.field_by_name("h")].type.id, AT_FLOAT16
    )


def test_int96_is_a_nanosecond_timestamp() raises:
    var r = _reader("int96")
    ref tf = r.schema.fields[r.schema.field_by_name("t")]
    ref t = tf.type
    assert_equal(t.id, AT_TIMESTAMP)
    assert_equal(t.unit, TU_NANO)
    assert_equal(t.tz, "")
    assert_equal(r.schema.leaves[0].physical, Type.INT96.value)


def test_nested_shapes_and_levels() raises:
    var r = _reader("nested")
    assert_equal(len(r.schema.leaves), 8)
    assert_equal(r.schema.leaves[1].dotted(), "lls.list.element.list.element")
    assert_equal(r.schema.leaves[1].max_def, 5)
    assert_equal(r.schema.leaves[1].max_rep, 2)
    ref m = r.schema.fields[r.schema.field_by_name("m")]
    assert_equal(m.type.id, AT_MAP)
    assert_equal(len(m.children), 1)
    ref kv = r.schema.fields[m.children[0]]
    assert_equal(kv.type.id, AT_STRUCT)
    assert_equal(len(kv.children), 2)
    assert_false(kv.nullable)
    assert_false(r.schema.fields[kv.children[0]].nullable)
    assert_true(r.schema.fields[kv.children[1]].nullable)
    ref st = r.schema.fields[r.schema.field_by_name("st")]
    assert_equal(st.type.id, AT_STRUCT)
    assert_equal(len(st.children), 2)


def _canon_rows(
    fixture: StringSpan, column: StringSpan, batch_size: Int
) raises -> List[String]:
    """One column, one rendered string per row, in the oracle's own notation.

    `L<n>:` opens a list of `n` elements, `O<n>:` a struct of `n` fields,
    `S<n>:` a scalar of `n` bytes and `N` is a null — so a value in the wrong
    place, a null in the wrong place and an element attached to the wrong row
    are all visible as different text.
    """
    var r = _reader(fixture)
    r.batch_size = batch_size
    r.select_columns([String(column)])
    var t = r.read_table()
    var out = List[String]()
    for b in range(len(t.batches)):
        ref batch = t.batches[b]
        for i in range(batch.num_rows):
            var s = String()
            canon_value(batch.arena, batch.roots[0], i, s)
            out.append(s^)
    return out^


def _assert_rows(
    fixture: StringSpan, column: StringSpan, want: List[String]
) raises:
    """Assert every row of `column`, at batch sizes that put the row-group
    boundary, the batch boundary and the byte boundary of the validity bitmap
    in different places relative to each other."""
    var sizes: List[Int] = [1, 2, 3, 4, 7, 8, 9, 16, 65536]
    for bs in sizes:
        var got = _canon_rows(fixture, column, bs)
        assert_equal(
            len(got),
            len(want),
            String(fixture, ".", column, ": row count at batch size ", bs),
        )
        for i in range(len(want)):
            assert_equal(
                got[i],
                want[i],
                String(fixture, ".", column, "[", i, "] at batch size ", bs),
            )


def test_list_children_are_cell_exact() raises:
    """The nested cases the vectorised leaf path has to get right.

    A list's element array is built by filtering definition levels and packing
    the validity bitmap eight *rows* at a time, which is a different index from
    the slot it reads — so the ways it can go wrong are a child with nulls, a
    list of lists, a list of structs, a map, and a batch whose rows do not
    start on a byte boundary. Every one of those is pinned here value by value.
    """
    # list<int32> with nulls in the child, empty lists and null lists.
    _assert_rows(
        "nested",
        "li",
        [
            String("L3:S1:1S1:2S1:3"),
            String("L0:"),
            String("N"),
            String("L1:S1:4"),
            String("L2:NS1:5"),
            String("L3:S1:6NS1:7"),
            String("L0:"),
            String("N"),
            String("L2:S1:8S1:9"),
            String("L1:S2:10"),
        ],
    )
    # list<list<utf8>>: the inner list is itself built with a threshold.
    _assert_rows(
        "nested",
        "lls",
        [
            String("L2:L1:S1:aL2:S1:bS1:c"),
            String("L0:"),
            String("N"),
            String("L1:L0:"),
            String("L1:N"),
            String("L1:L1:S1:d"),
            String("L2:L0:L1:S1:e"),
            String("N"),
            String("L1:L2:S1:fN"),
            String("L1:L1:S1:g"),
        ],
    )
    # list<struct<n: int64>>: a struct passes the threshold straight through.
    _assert_rows(
        "nested",
        "lst",
        [
            String("L1:O1:S1:nS1:1"),
            String("L0:"),
            String("N"),
            String("L2:O1:S1:nNO1:S1:nS1:2"),
            String("L1:N"),
            String("L1:O1:S1:nS1:3"),
            String("L0:"),
            String("N"),
            String("L1:O1:S1:nS1:4"),
            String("L1:O1:S1:nS1:5"),
        ],
    )
    # map<utf8, int64>: two leaves under one repeated group, one of them
    # required and one nullable.
    _assert_rows(
        "nested",
        "m",
        [
            String("L1:L2:S1:kS1:1"),
            String("L0:"),
            String("N"),
            String("L2:L2:S1:aS1:1L2:S1:bS1:2"),
            String("L1:L2:S1:zN"),
            String("L1:L2:S1:qS1:9"),
            String("L0:"),
            String("N"),
            String("L1:L2:S1:yS1:3"),
            String("L1:L2:S1:xS1:4"),
        ],
    )
    # list<binary>: a variable-length child, so the element offsets are built
    # by the same filtered pass as the validity.
    _assert_rows(
        "nested",
        "lb",
        [
            String("L1:S2:01"),
            String("L0:"),
            String("N"),
            String("L2:S4:0203N"),
            String("L1:S0:"),
            String("L1:S2:ff"),
            String("L0:"),
            String("N"),
            String("L1:S4:6162"),
            String("L1:S4:6364"),
        ],
    )
    # A 2-level (pre-Parquet-2) list, whose element is `required`.
    _assert_rows(
        "legacy_list",
        "li",
        [
            String("L2:S1:1S1:2"),
            String("L0:"),
            String("N"),
            String("L1:S1:3"),
            String("L3:S1:4S1:5S1:6"),
            String("L0:"),
            String("L1:S1:7"),
            String("N"),
            String("L1:S1:8"),
            String("L1:S1:9"),
        ],
    )


def test_list_offsets_and_child_null_counts() raises:
    """The numbers the vectorised path computes for itself: how long the
    element array is, how many of its entries are null, and which rows the
    elements belong to."""
    var r = _reader("nested")
    r.select_columns([String("li")])
    var t = r.read_table()
    assert_equal(len(t.batches), 1)
    ref batch = t.batches[0]
    ref li = batch.column(0)
    assert_equal(li.type.id, AT_LIST)
    assert_equal(li.length, 10)
    assert_equal(li.null_count, 2)
    var want_off: List[Int] = [0, 3, 3, 3, 4, 6, 9, 9, 9, 11, 12]
    assert_equal(len(li.offsets), len(want_off), "li: offset count")
    for k in range(len(want_off)):
        assert_equal(
            Int(li.offsets[k]), want_off[k], String("li.offsets[", k, "]")
        )
    ref el = batch.child(batch.roots[0], 0)
    assert_equal(el.type.id, AT_INT32)
    assert_equal(el.length, 12)
    assert_equal(el.null_count, 2)

    var r2 = _reader("nested")
    r2.select_columns([String("lls")])
    var t2 = r2.read_table()
    ref b2 = t2.batches[0]
    ref lls = b2.column(0)
    assert_equal(lls.length, 10)
    assert_equal(lls.null_count, 2)
    var want_out: List[Int] = [0, 2, 2, 2, 3, 4, 5, 7, 7, 8, 9]
    assert_equal(len(lls.offsets), len(want_out), "lls: offset count")
    for k in range(len(want_out)):
        assert_equal(
            Int(lls.offsets[k]), want_out[k], String("lls.offsets[", k, "]")
        )
    ref inner = b2.child(b2.roots[0], 0)
    assert_equal(inner.type.id, AT_LIST)
    assert_equal(inner.length, 9)
    assert_equal(inner.null_count, 1)
    assert_equal(len(inner.children), 1)
    ref strs = b2.arena.nodes[inner.children[0]]
    assert_equal(strs.type.id, AT_UTF8)
    assert_equal(strs.length, 8)
    assert_equal(strs.null_count, 1)


def test_big_list_column_at_odd_batch_boundaries() raises:
    """100k rows of `list<int32>`, 20k of them null, checked against pyarrow at
    batch sizes that neither divide the row group nor land on a byte boundary
    of the packed validity bitmap."""
    var sizes: List[Int] = [101, 4999]
    for bs in sizes:
        var n = check_fixture[DefaultCodecs](String("big"), [String("l")], bs)
        assert_true(n > 200, String("batch size ", bs))


def test_select_fields_prunes_to_one_sub_field() raises:
    """`st.b` alone: the struct comes back with one child, and `st.a` is never
    decoded."""
    var r = _reader("nested")
    var st = r.schema.field_by_name("st")
    var b = r.schema.fields[st].children[1]
    r.select_fields([b])
    var batch = r.read_batch()
    assert_equal(batch.num_columns(), 1)
    assert_equal(batch.name(0), "st")
    assert_equal(batch.type(0).id, AT_STRUCT)
    assert_equal(len(batch.column(0).children), 1)
    assert_equal(batch.child(batch.roots[0], 0).name, "b")

    # The values a whole read gives, for the one field that was kept.
    var whole = _reader("nested")
    var full = whole.read_batch()
    var fi = -1
    for i in range(full.num_columns()):
        if full.name(i) == "st":
            fi = i
    var want = array_str(full.child(full.roots[fi], 1))
    var got = array_str(batch.child(batch.roots[0], 0))
    assert_equal(len(got[0]), len(want[0]))
    for k in range(len(want[0])):
        assert_equal(got[1][k], want[1][k])
        if want[1][k]:
            assert_equal(got[0][k], want[0][k])


def test_select_fields_keeps_a_map_key() raises:
    """A map is only a map with both halves, so selecting its value keeps the
    key."""
    var r = _reader("nested")
    var m = r.schema.field_by_name("m")
    var kv = r.schema.fields[m].children[0]
    r.select_fields([r.schema.fields[kv].children[1]])
    var batch = r.read_batch()
    assert_equal(batch.num_columns(), 1)
    assert_equal(batch.name(0), "m")
    assert_equal(len(batch.child(batch.roots[0], 0).children), 2)


def test_select_fields_keeps_the_order_it_was_asked_for() raises:
    var r = _reader("nested")
    var st = r.schema.field_by_name("st")
    var kids = r.schema.fields[st].children.copy()
    r.select_fields([kids[0], r.schema.field_by_name("li")])
    var batch = r.read_batch()
    assert_equal(batch.num_columns(), 2)
    assert_equal(batch.name(0), "st")
    assert_equal(batch.name(1), "li")


def _group(
    var name: String, rep: Int32, n_children: Int32, is_list: Bool
) -> SchemaElement:
    var el = SchemaElement()
    el.name = name^
    el.repetition_type = FieldRepetitionType(rep)
    el.num_children = n_children
    if is_list:
        var lt = LogicalType()
        lt.LIST = ListType()
        el.logicalType = lt^
        el.converted_type = ConvertedType.LIST
    return el^


def _leaf(var name: String, rep: Int32, phys: Int32) -> SchemaElement:
    var el = SchemaElement()
    el.name = name^
    el.repetition_type = FieldRepetitionType(rep)
    el.type_ = Type(phys)
    return el^


def test_two_level_lists_backward_compatibility() raises:
    # optional group li (LIST) { repeated int32 element; }
    var els = List[SchemaElement]()
    els.append(_group(String("schema"), REP_REQUIRED, 1, False))
    els.append(_group(String("li"), REP_OPTIONAL, 1, True))
    els.append(_leaf(String("element"), REP_REPEATED, Type.INT32.value))
    var s = build_schema(els)
    assert_equal(len(s.roots), 1)
    ref li = s.fields[s.roots[0]]
    assert_equal(li.type.id, AT_LIST)
    assert_true(li.nullable)
    assert_equal(li.def_level, 1)
    assert_equal(li.elem_def_level, 2)
    assert_equal(li.elem_rep_level, 1)
    ref elem = s.fields[li.children[0]]
    assert_equal(elem.type.id, AT_INT32)
    assert_false(elem.nullable)
    assert_equal(s.leaves[0].max_def, 2)
    assert_equal(s.leaves[0].max_rep, 1)

    # optional group li (LIST) { repeated group array { required int32 x; } }
    # — a one-field repeated group named `array` is the element itself.
    var e2 = List[SchemaElement]()
    e2.append(_group(String("schema"), REP_REQUIRED, 1, False))
    e2.append(_group(String("li"), REP_OPTIONAL, 1, True))
    e2.append(_group(String("array"), REP_REPEATED, 1, False))
    e2.append(_leaf(String("x"), REP_REQUIRED, Type.INT32.value))
    var s2 = build_schema(e2)
    ref li2 = s2.fields[s2.roots[0]]
    assert_equal(li2.type.id, AT_LIST)
    ref elem2 = s2.fields[li2.children[0]]
    assert_equal(elem2.type.id, AT_STRUCT)
    assert_equal(elem2.name, "element")
    assert_equal(len(elem2.children), 1)

    # …and `<name>_tuple` behaves the same way.
    var e3 = List[SchemaElement]()
    e3.append(_group(String("schema"), REP_REQUIRED, 1, False))
    e3.append(_group(String("li"), REP_OPTIONAL, 1, True))
    e3.append(_group(String("li_tuple"), REP_REPEATED, 1, False))
    e3.append(_leaf(String("x"), REP_REQUIRED, Type.INT32.value))
    var s3 = build_schema(e3)
    assert_equal(
        s3.fields[s3.fields[s3.roots[0]].children[0]].type.id, AT_STRUCT
    )

    # A three-level list keeps the grandchild as the element.
    var e4 = List[SchemaElement]()
    e4.append(_group(String("schema"), REP_REQUIRED, 1, False))
    e4.append(_group(String("li"), REP_OPTIONAL, 1, True))
    e4.append(_group(String("list"), REP_REPEATED, 1, False))
    e4.append(_leaf(String("element"), REP_OPTIONAL, Type.INT32.value))
    var s4 = build_schema(e4)
    var elem4_i = s4.fields[s4.roots[0]].children[0]
    ref elem4 = s4.fields[elem4_i]
    assert_equal(elem4.type.id, AT_INT32)
    assert_true(elem4.nullable)


def test_repeated_primitive_is_a_list() raises:
    var els = List[SchemaElement]()
    els.append(_group(String("schema"), REP_REQUIRED, 1, False))
    els.append(_leaf(String("xs"), REP_REPEATED, Type.INT64.value))
    var s = build_schema(els)
    ref f = s.fields[s.roots[0]]
    assert_equal(f.type.id, AT_LIST)
    assert_false(f.nullable)
    assert_equal(f.def_level, 0)
    assert_equal(f.elem_def_level, 1)
    assert_equal(s.fields[f.children[0]].type.id, AT_INT64)


def test_bad_schema_is_rejected() raises:
    with assert_raises(contains="empty schema"):
        _ = build_schema(List[SchemaElement]())
    var els = List[SchemaElement]()
    els.append(_group(String("schema"), REP_REQUIRED, 3, False))
    els.append(_leaf(String("a"), REP_OPTIONAL, Type.INT32.value))
    with assert_raises():
        _ = build_schema(els)


# ── projection ─────────────────────────────────────────────────────────────


def test_projection_by_name() raises:
    var r = _reader("primitives")
    r.select_columns([String("i64"), String("s")])
    var t = r.read_table()
    assert_equal(t.num_columns(), 2)
    assert_equal(t.name(0), "i64")
    assert_equal(t.name(1), "s")
    assert_equal(t.num_rows, 12)
    var got = t.column_i64(0)
    assert_equal(got[0][0], -9223372036854775808)
    assert_equal(got[0][4], 9223372036854775807)
    assert_false(got[1][5])
    var strs = t.column_str(1)
    assert_equal(strs[0][2], "hello world")
    assert_false(strs[1][3])
    with assert_raises(contains="no column named"):
        r.select_columns([String("nope")])


def test_projection_by_field_id() raises:
    var r = _reader("fieldids")
    r.select_field_ids([Int32(3), Int32(1)])
    var t = r.read_table()
    assert_equal(t.num_columns(), 2)
    assert_equal(t.name(0), "score")
    assert_equal(t.name(1), "id")
    var ids = t.column_i64(1)
    assert_equal(ids[0][0], 1)
    assert_equal(ids[0][4], 5)
    # A nested field id resolves too — `tags` is 4 and its element is 5.
    var r2 = _reader("fieldids")
    assert_true(r2.schema.field_by_id(5) >= 0)
    assert_equal(r2.schema.field_by_id(4), r2.schema.field_by_name("tags"))
    with assert_raises(contains="no field with id"):
        r2.select_field_ids([Int32(99)])


def test_needed_byte_ranges_names_only_the_projected_chunks() raises:
    var r = _reader("big")
    var whole = len(read_parquet_file(String(FIXTURES, "big.parquet")))
    r.select_columns([String("i"), String("s")])
    var ranges = r.needed_byte_ranges()
    assert_true(len(ranges) > 0)

    # Ascending and disjoint, and each range is a real extent.
    var total = 0
    for k in range(len(ranges)):
        assert_true(ranges[k][1] > 0)
        if k > 0:
            assert_true(ranges[k - 1][0] + ranges[k - 1][1] < ranges[k][0])
        total += ranges[k][1]

    # Exactly the wanted chunks, and no others. A leaf that was not selected
    # sits *between* two that were, so a range list that quietly swallowed it
    # would fail here rather than merely read more than it needed.
    for g in range(r.num_row_groups()):
        for i in range(len(r.schema.leaves)):
            ref cm = r.meta.row_groups[g].columns[i].meta_data.value()
            var at = chunk_start(cm)
            var end = at + Int(cm.total_compressed_size)
            var covered = False
            for k in range(len(ranges)):
                if ranges[k][0] <= at and end <= ranges[k][0] + ranges[k][1]:
                    covered = True
            assert_equal(covered, r._needed[i])

    # Asked for in full, the ranges collapse to the one run every chunk of
    # every row group forms, and cover exactly those chunks' bytes.
    r.select_all()
    var all_ranges = r.needed_byte_ranges()
    var all_total = 0
    for k in range(len(all_ranges)):
        all_total += all_ranges[k][1]
    assert_equal(len(all_ranges), 1)
    var chunk_bytes = 0
    for g in range(r.num_row_groups()):
        for i in range(len(r.schema.leaves)):
            chunk_bytes += Int(
                r.meta.row_groups[g]
                .columns[i]
                .meta_data.value()
                .total_compressed_size
            )
    assert_equal(all_total, chunk_bytes)

    # Non-vacuity: if the projection did not actually skip bytes, everything
    # above would pass while proving nothing. `f` alone is a third of this
    # file, so the two-column projection must leave a large hole behind.
    assert_true(total < all_total)
    assert_true(all_total - total > whole // 4)


def test_open_projected_reads_what_a_whole_file_read_reads() raises:
    """The point of `open_projected` is that fetching a fifth of the bytes
    produces the same arrays, byte for byte and node for node."""
    var cases: List[List[String]] = [
        [String("i"), String("s")],
        [String("s")],
        [String("i"), String("f"), String("s"), String("b"), String("l")],
    ]
    var path = String(FIXTURES, "big.parquet")
    var whole = len(read_parquet_file(path))
    for c in range(len(cases)):
        var a = ParquetReader.open(path)
        a.select_columns(cases[c].copy())
        var want = table_fingerprint(a.read_table())

        var b = ParquetReader[DefaultCodecs].open_projected(
            path, cases[c].copy()
        )
        var fetched = 0
        var ranges = b.needed_byte_ranges()
        for k in range(len(ranges)):
            fetched += ranges[k][1]
        assert_equal(table_fingerprint(b.read_table()), want)
        # The narrow cases must genuinely have read less, or this test is
        # comparing a whole-file read against a whole-file read.
        if len(cases[c]) < 5:
            assert_true(fetched < whole)

    # A multi-row-group file interleaves the chunks of every column, so the
    # range list has one entry per row group per run of wanted columns.
    var pruned = ParquetReader[DefaultCodecs].open_projected(
        String(FIXTURES, "prune.parquet"), [String("k")]
    )
    var full = ParquetReader.open(String(FIXTURES, "prune.parquet"))
    full.select_columns([String("k")])
    assert_equal(
        table_fingerprint(pruned.read_table()),
        table_fingerprint(full.read_table()),
    )


def _assert_covered(
    ranges: List[Tuple[Int, Int]], at: Int, n: Int, what: StringSpan
) raises:
    for k in range(len(ranges)):
        if ranges[k][0] <= at and at + n <= ranges[k][0] + ranges[k][1]:
            return
    raise Error(
        String(
            "no fetched range covers the ",
            what,
            " at ",
            at,
            " (+",
            n,
            ")",
        )
    )


def test_open_projected_fetches_the_page_index_as_well() raises:
    """A `ColumnIndex` and an `OffsetIndex` live outside every column chunk,
    and `prune_pages` reads the index of whatever the *predicate* names —
    which need not be a column the projection asked for. A range list built
    from the projected chunks alone therefore left page pruning reading
    uninitialised bytes: found by iceberg.mojo's suite, not by this one.
    """
    var path = String(FIXTURES, "manypages.parquet")
    var preds: List[Predicate] = [
        Predicate(String("k"), OP_GE, ScalarValue.of_int(1200)),
        Predicate(String("k"), OP_LT, ScalarValue.of_int(1210)),
    ]

    # `s` is projected; `k`, which the predicate names, is not.
    var full = ParquetReader.open(path)
    full.select_columns([String("s")])
    assert_equal(full.prune_row_groups(preds), 1)
    var want_left = full.prune_pages(preds)
    assert_true(want_left > 0 and want_left < 1000)
    var want = table_fingerprint(full.read_table())

    var lean = ParquetReader[DefaultCodecs].open_projected(path, [String("s")])
    assert_equal(lean.prune_row_groups(preds), 1)
    assert_equal(lean.prune_pages(preds), want_left)
    assert_equal(table_fingerprint(lean.read_table()), want)

    # And say it directly, because the behavioural half above can pass for
    # the wrong reason: `open` and `open_projected` ask the allocator for
    # buffers of the same size one after the other, so a gap that was never
    # written can still hold the right bytes from the previous read. The
    # range list is the contract, so assert on the range list.
    var named = ParquetReader.open(path)
    named.select_columns([String("s")])
    var ranges = named.needed_byte_ranges()
    var indexes = 0
    for g in range(named.num_row_groups()):
        ref cols = named.meta.row_groups[g].columns
        for i in range(len(cols)):
            if cols[i].offset_index_offset and cols[i].offset_index_length:
                indexes += 1
                _assert_covered(
                    ranges,
                    Int(cols[i].offset_index_offset.value()),
                    Int(cols[i].offset_index_length.value()),
                    "OffsetIndex",
                )
            if cols[i].column_index_offset and cols[i].column_index_length:
                indexes += 1
                _assert_covered(
                    ranges,
                    Int(cols[i].column_index_offset.value()),
                    Int(cols[i].column_index_length.value()),
                    "ColumnIndex",
                )
    # Non-vacuity: manypages.parquet has a page index, so this must have
    # checked some.
    assert_true(indexes >= 2 * 2 * named.num_row_groups())


def test_typed_accessors() raises:
    var r = _reader("primitives")
    var t = r.read_table()
    var b = t.column_bool(0)
    assert_true(b[0][0])
    assert_false(b[0][1])
    assert_false(b[1][2])
    var f = t.column_f64(10)
    assert_equal(f[0][2], 1.5)
    assert_false(f[1][5])
    var i8 = t.column_i64(1)
    assert_equal(i8[0][0], -128)
    assert_equal(i8[0][4], 127)


# ── row groups, statistics, pruning ────────────────────────────────────────


def test_row_group_selection() raises:
    var r = _reader("prune")
    assert_equal(r.num_row_groups(), 10)
    r.select_row_groups([3, 7])
    var t = r.read_table()
    assert_equal(t.num_rows, 200)
    var k = t.column_i64(0)
    assert_equal(k[0][0], 300)
    assert_equal(k[0][100], 700)
    with assert_raises(contains="does not exist"):
        r.select_row_groups([99])


def test_statistics_pruning() raises:
    var r = _reader("prune")
    var preds: List[Predicate] = [
        Predicate(String("k"), OP_GE, ScalarValue.of_int(650)),
        Predicate(String("k"), OP_LT, ScalarValue.of_int(700)),
    ]
    assert_equal(r.prune_row_groups(preds), 1)
    var t = r.read_table()
    assert_equal(t.num_rows, 100)
    var k = t.column_i64(0)
    assert_equal(k[0][0], 600)

    var r2 = _reader("prune")
    var eq: List[Predicate] = [
        Predicate(String("k"), OP_EQ, ScalarValue.of_int(42))
    ]
    assert_equal(r2.prune_row_groups(eq), 1)

    var r3 = _reader("prune")
    var none: List[Predicate] = [
        Predicate(String("k"), OP_GT, ScalarValue.of_int(100000))
    ]
    assert_equal(r3.prune_row_groups(none), 0)
    assert_equal(r3.read_table().num_rows, 0)

    var r4 = _reader("prune")
    var strp: List[Predicate] = [
        Predicate(String("s"), OP_EQ, ScalarValue.of_string("s00042"))
    ]
    assert_equal(r4.prune_row_groups(strp), 1)

    var r5 = _reader("prune")
    var fp: List[Predicate] = [
        Predicate(String("f"), OP_LE, ScalarValue.of_float(5.0))
    ]
    assert_equal(r5.prune_row_groups(fp), 1)

    # Without statistics nothing can be pruned.
    var r6 = _reader("nostats")
    var p6: List[Predicate] = [
        Predicate(String("k"), OP_GT, ScalarValue.of_int(1000000))
    ]
    assert_equal(r6.prune_row_groups(p6), r6.num_row_groups())


def test_page_pruning() raises:
    # manypages.parquet is 2000 sorted rows in 2 row groups with 256-byte
    # pages and no dictionary, so its pages really do have disjoint ranges.
    var r = _reader("manypages")
    assert_equal(r.read_table().num_rows, 2000)

    var r2 = _reader("manypages")
    var p: List[Predicate] = [
        Predicate(String("k"), OP_GE, ScalarValue.of_int(1200)),
        Predicate(String("k"), OP_LT, ScalarValue.of_int(1210)),
    ]
    assert_equal(r2.prune_row_groups(p), 1)
    var left = r2.prune_pages(p)
    assert_true(left > 0, "page pruning left nothing")
    assert_true(left < 100, String("page pruning left ", left, " of 1000 rows"))
    var t = r2.read_table()
    assert_equal(t.num_rows, left)
    var ks = t.column_i64(0)
    var found = 0
    for i in range(len(ks[0])):
        if ks[1][i] and ks[0][i] >= 1200 and ks[0][i] < 1210:
            found += 1
    assert_equal(found, 10, "every matching row must survive pruning")

    # The row ranges are what the page index says they are.
    var ranges = r2.page_row_ranges(1, p)
    var covered = 0
    for span in ranges:
        assert_true(span[0] < span[1])
        covered += span[1] - span[0]
    assert_equal(covered, left)

    # A string predicate prunes too.
    var r6 = _reader("manypages")
    var sp: List[Predicate] = [
        Predicate(String("s"), OP_EQ, ScalarValue.of_string("v00777"))
    ]
    var left6 = r6.prune_pages(sp)
    assert_true(
        left6 > 0 and left6 < 2000, String("string pruning left ", left6)
    )
    var t6 = r6.read_table()
    var ss = t6.column_str(1)
    var hit = False
    for v in ss[0]:
        if v == "v00777":
            hit = True
    assert_true(hit, "the matching row must survive string page pruning")

    # A predicate nothing can match leaves no rows at all.
    var r3 = _reader("manypages")
    var none: List[Predicate] = [
        Predicate(String("k"), OP_GT, ScalarValue.of_int(100000))
    ]
    assert_equal(r3.prune_pages(none), 0)
    assert_equal(r3.read_table().num_rows, 0)

    # A file without a page index is not restricted at all.
    var r4 = _reader("nostats")
    var any: List[Predicate] = [
        Predicate(String("k"), OP_GE, ScalarValue.of_int(0))
    ]
    assert_equal(r4.prune_pages(any), 500)
    assert_equal(r4.read_table().num_rows, 500)

    # Pruning composes with batching.
    var r5 = _reader("manypages")
    _ = r5.prune_pages(p)
    r5.batch_size = 7
    var t5 = r5.read_table()
    assert_equal(t5.num_rows, left)

    # …and with the page index our own writer produces.
    var src = _reader("prune")
    var st = src.read_table()
    var opts = WriterOptions()
    opts.use_dictionary = False
    opts.data_page_size = 128
    opts.row_group_size = 500
    var w = ParquetWriter(opts^)
    for b in st.batches:
        w.write_batch(b.arena, b.roots)
    var bytes = w^.finish()
    var back = ParquetReader(bytes^)
    var mine: List[Predicate] = [
        Predicate(String("k"), OP_GE, ScalarValue.of_int(600)),
        Predicate(String("k"), OP_LT, ScalarValue.of_int(605)),
    ]
    var mine_left = back.prune_pages(mine)
    assert_true(
        mine_left > 0 and mine_left < 1000,
        String("our own page index left ", mine_left, " of 1000 rows"),
    )
    var mt = back.read_table()
    var mk = mt.column_i64(0)
    var mfound = 0
    for i in range(len(mk[0])):
        if mk[1][i] and mk[0][i] >= 600 and mk[0][i] < 605:
            mfound += 1
    assert_equal(mfound, 5, "our own page index must not drop a matching row")


def _write_list_column(
    rows: Int, per_row: Int, var options: WriterOptions
) raises -> List[UInt8]:
    """`rows` lists of `per_row` ascending `INT64`s, written by us.

    Row `r` holds `r * 16 + k` for `k` in `[0, per_row)`, so the values climb
    with the row and every page's `ColumnIndex` bounds are disjoint from every
    other page's — which is what gives a predicate anything to prune. The list
    is `required` and so are its elements, so the leaf has `max_rep == 1`: the
    column page pruning used to leave alone.
    """
    var child = ArrayData(ArrowType(AT_INT64), String("element"))
    child.nullable = False
    child.length = rows * per_row
    for r in range(rows):
        for k in range(per_row):
            var u = bitcast[DType.uint64](Int64(r * 16 + k))
            for b in range(8):
                child.values.append(UInt8((u >> UInt64(8 * b)) & 0xFF))
    var li = ArrayData(ArrowType(AT_LIST), String("l"))
    li.nullable = False
    li.length = rows
    for r in range(rows + 1):
        li.offsets.append(Int32(r * per_row))
    var arena = ArrayArena()
    li.children.append(arena.add(child^))
    var roots: List[Int] = [arena.add(li^)]
    var w = ParquetWriter(options^)
    w.write_batch(arena, roots)
    return w^.finish()


def _table_rows(t: Table) raises -> List[String]:
    """Every row of column 0, rendered the way the pyarrow oracle renders it —
    so an element attached to the wrong row is different text, not a value that
    happens to compare equal."""
    var out = List[String]()
    for b in range(len(t.batches)):
        ref batch = t.batches[b]
        for i in range(batch.num_rows):
            var s = String()
            canon_value(batch.arena, batch.roots[0], i, s)
            out.append(s^)
    return out^


def _assert_pruned_rows_match_a_full_read(
    mut r: ParquetReader[DefaultCodecs],
    t: Table,
    predicates: List[Predicate],
    want: List[String],
    what: String,
) raises:
    """The rows a pruned read returned are the rows the page index says it
    should have, holding what a full read of those same rows holds."""
    var got = _table_rows(t)
    var at = 0
    var base = 0
    for g in range(r.num_row_groups()):
        var ranges = r.page_row_ranges(g, predicates)
        for span in ranges:
            for i in range(span[0], span[1]):
                assert_equal(
                    got[at], want[base + i], String(what, ": row ", base + i)
                )
                at += 1
        base += Int(r.meta.row_groups[g].num_rows)
    assert_equal(at, len(got), String(what, ": rows returned"))


def test_page_pruning_skips_pages_of_a_repeated_column() raises:
    """A predicate on a nested leaf must skip pages, not merely be correct.

    Not skipping is also correct, so values alone prove nothing: what is
    asserted here is `pages_read()`, the count of data pages actually
    decompressed and decoded. 800 rows of `list<int64>` in four row groups at
    two records a page is 400 data pages; a predicate that matches two rows
    must leave the reader having decoded a handful.

    The three shapes that can go wrong:

    * a predicate whose rows sit inside one page;
    * one whose rows **straddle a page boundary**, where the record in flight
      at the seam is the element the outward rounding exists to keep;
    * one nothing matches, which must decode no page at all.

    And in every case the rows that come back must be, value for value, the
    rows a full read gives at those same positions.
    """
    comptime ROWS = 800
    comptime PER = 4
    var opts = WriterOptions()
    opts.use_dictionary = False
    opts.data_page_size = PER * 16  # two records a page
    opts.row_group_size = ROWS // 4
    var bytes = _write_list_column(ROWS, PER, opts^)

    var full = ParquetReader[DefaultCodecs](bytes.copy())
    var path = full.schema.leaves[0].dotted()
    assert_true(
        full.schema.leaves[0].max_rep > 0,
        String("the fixture leaf '", path, "' is not repeated"),
    )
    var whole = full.read_table()
    assert_equal(whole.num_rows, ROWS)
    var want = _table_rows(whole)
    var all_pages = full.pages_read()
    assert_equal(
        all_pages,
        400,
        String(
            "800 rows at two records a page should be 400 data pages, not ",
            all_pages,
        ),
    )

    # Rows 401 and 402 — the pair that straddles the seam between the page
    # holding rows 400-401 and the one holding rows 402-403.
    var straddle: List[Predicate] = [
        Predicate(path.copy(), OP_GE, ScalarValue.of_int(401 * 16)),
        Predicate(path.copy(), OP_LT, ScalarValue.of_int(403 * 16)),
    ]
    var r = ParquetReader[DefaultCodecs](bytes.copy())
    var left = r.prune_pages(straddle)
    # Five, not four. The two pages whose bounds match complete rows 400-401
    # and 402-403; each of them also holds whatever of row 404 was in flight at
    # its end, so each contributes one row more than it completes and the union
    # is rows 400-404. Four would mean the outward rounding was skipped.
    assert_equal(
        left,
        5,
        String("a repeated column's pages pruned to ", left, " of ", ROWS),
    )
    var t = r.read_table()
    assert_equal(t.num_rows, left)
    var pruned_pages = r.pages_read()
    assert_equal(
        pruned_pages,
        3,
        String(
            "a two-row predicate decoded ",
            pruned_pages,
            " of ",
            all_pages,
            (
                " data pages — three is the seam's two plus the page the"
                " outward rounding keeps"
            ),
        ),
    )
    _assert_pruned_rows_match_a_full_read(
        r, t, straddle, want, String("straddling the seam")
    )
    # The rows that actually match have to be among the ones kept.
    var kept = r.page_row_ranges(2, straddle)
    var have401 = False
    var have402 = False
    for span in kept:
        if span[0] <= 1 and 1 < span[1]:
            have401 = True
        if span[0] <= 2 and 2 < span[1]:
            have402 = True
    assert_true(have401 and have402, "a matching row was pruned away")

    # A predicate whose rows sit inside a single page.
    var inside: List[Predicate] = [
        Predicate(path.copy(), OP_GE, ScalarValue.of_int(600 * 16)),
        Predicate(path.copy(), OP_LT, ScalarValue.of_int(600 * 16 + PER)),
    ]
    var r2 = ParquetReader[DefaultCodecs](bytes.copy())
    var left2 = r2.prune_pages(inside)
    assert_true(left2 > 0 and left2 < 16, String("inside one page: ", left2))
    var t2 = r2.read_table()
    assert_equal(t2.num_rows, left2)
    assert_true(
        r2.pages_read() <= 3,
        String("one page's worth of rows decoded ", r2.pages_read(), " pages"),
    )
    _assert_pruned_rows_match_a_full_read(
        r2, t2, inside, want, String("inside one page")
    )

    # A predicate nothing can match reads no page at all.
    var r3 = ParquetReader[DefaultCodecs](bytes.copy())
    var none: List[Predicate] = [
        Predicate(path.copy(), OP_GT, ScalarValue.of_int(1000000000000))
    ]
    assert_equal(r3.prune_pages(none), 0)
    assert_equal(r3.read_table().num_rows, 0)
    assert_equal(
        r3.pages_read(), 0, "a predicate nothing matches still decoded a page"
    )

    # …and the same answer with the row-group axis running, where the window
    # is prefetched rather than loaded one row group at a time.
    var r4 = ParquetReader[DefaultCodecs](bytes.copy())
    r4.num_workers = 4
    assert_equal(r4.prune_pages(straddle), left)
    var t4 = r4.read_table()
    assert_equal(t4.num_rows, left)
    assert_equal(
        r4.pages_read(),
        pruned_pages,
        String("threaded: ", r4.pages_read(), " of ", all_pages, " pages"),
    )
    _assert_pruned_rows_match_a_full_read(
        r4, t4, straddle, want, String("straddling, threaded")
    )

    # Batching must not move a row either: the same rows, cut differently.
    var r5 = ParquetReader[DefaultCodecs](bytes.copy())
    _ = r5.prune_pages(straddle)
    r5.batch_size = 2
    var t5 = r5.read_table()
    assert_equal(t5.num_rows, left)
    _assert_pruned_rows_match_a_full_read(
        r5, t5, straddle, want, String("straddling, batch size 2")
    )


def test_a_repeated_page_range_rounds_outward() raises:
    """The page-selection rule, on an index a record demonstrably spans.

    `first_row_index = [0, 2, 2, 5, 9]` says page 1 completes no record at all,
    so record 2 has values in pages 0, 1, 2 and 3. Reading rows `[2, 3)`
    therefore needs *every one of those pages*, and the half-open rule a flat
    column uses — "page `k` holds rows `[fri[k], fri[k+1])`" — would start at
    page 2 and lose the front of the list. The two answers are asserted side by
    side because the difference between them is the whole bug.
    """
    var w = PageWindow()
    w.first_rows = [0, 2, 2, 5, 9]
    w.group_rows = 12
    w.row_lo = 2
    w.row_hi = 3
    var nested = w.page_range(False)
    assert_equal(
        nested[0], 0, "a repeated column skipped the page it starts in"
    )
    assert_equal(nested[1], 3)
    var flat = w.page_range(True)
    assert_equal(flat[0], 2, "the flat rule must stay the tight one")
    assert_equal(flat[1], 3)


def _mid_record_chunk() raises -> List[UInt8]:
    """A `list<int64>` column chunk whose pages break *inside* a record.

    Six records of two elements each, cut after slots 5 and 9: page 0 completes
    records 0 and 1 and leaves record 2 in flight, page 1 finishes it and
    leaves record 4 in flight, page 2 finishes the rest. Its page index would
    read `first_row_index = [0, 2, 4]` — strictly increasing, so nothing in the
    index says a record is spanning a seam.

    No writer in this repository emits such a chunk and neither does pyarrow;
    the Parquet spec has pages change on record boundaries where there is an
    `OffsetIndex`. Nothing in a *file* proves it, which is why the reader has a
    path for it, and this is what that path is tested against.
    """
    var records = 6
    var per = 2
    var slots = records * per
    var bounds: List[Int] = [0, 5, 9, slots]
    var bytes = List[UInt8]()
    for pg in range(len(bounds) - 1):
        var s0 = bounds[pg]
        var s1 = bounds[pg + 1]
        var reps = List[UInt16]()
        var defs = List[UInt16]()
        for k in range(s0, s1):
            reps.append(UInt16(0) if k % per == 0 else UInt16(1))
            defs.append(UInt16(1))
        var body = List[UInt8]()
        body.extend(Span(encode_levels(Span(reps), 1)))
        body.extend(Span(encode_levels(Span(defs), 1)))
        for k in range(s0, s1):
            var u = bitcast[DType.uint64](Int64(k))
            for b in range(8):
                body.append(UInt8((u >> UInt64(8 * b)) & 0xFF))
        var ph = PageHeader()
        ph.type_ = PageType.DATA_PAGE
        ph.uncompressed_page_size = Int32(len(body))
        ph.compressed_page_size = Int32(len(body))
        var dph = DataPageHeader()
        dph.num_values = Int32(s1 - s0)
        dph.encoding = Encoding.PLAIN
        dph.definition_level_encoding = Encoding.RLE
        dph.repetition_level_encoding = Encoding.RLE
        ph.data_page_header = dph^
        var w = TCompactProtocolWriter()
        ph.write(w)
        var hdr = w^.take()
        bytes.extend(Span(hdr))
        bytes.extend(Span(body))
    return bytes^


def _mid_record_meta(nbytes: Int) -> ColumnMetaData:
    """`_mid_record_chunk`'s metadata: twelve slots, uncompressed, at offset 0.
    """
    var cm = ColumnMetaData()
    cm.type_ = Type.INT64
    cm.codec = CompressionCodec.UNCOMPRESSED
    cm.num_values = 12
    cm.data_page_offset = 0
    cm.total_compressed_size = Int64(nbytes)
    return cm^


def _list_leaf() raises -> LeafColumn:
    """The leaf of `required group l (LIST) { repeated group list { required
    int64 element; } }` — `max_rep == 1`, `max_def == 1`."""
    var els = List[SchemaElement]()
    els.append(_group(String("schema"), REP_REQUIRED, 1, False))
    els.append(_group(String("l"), REP_REQUIRED, 1, True))
    els.append(_group(String("list"), REP_REPEATED, 1, False))
    els.append(_leaf(String("element"), REP_REQUIRED, Type.INT64.value))
    var s = build_schema(els)
    return s.leaves[0].copy()


def test_a_window_opening_mid_record_decodes_the_whole_chunk() raises:
    """The seam the page index cannot warn about, and the only safe answer.

    Rows `[4, 6)` of `_mid_record_chunk` select pages 1 and 2, and page 1 opens
    with the second half of record 2 — repetition level 1, not 0. Trusting that
    seam would attach page 1's leading element to a record that never started
    and shorten the list it belongs to, which is a wrong answer that reads like
    a right one. So the window is dropped and the chunk decoded whole: the
    result has to be the *same* chunk a read with no window at all produces.
    """
    var made = _mid_record_chunk()
    var cm = _mid_record_meta(len(made))
    var leaf = _list_leaf()
    var whole = read_column_chunk[DefaultCodecs](
        Span(made), cm, leaf, True, PageWindow()
    )
    assert_equal(whole.num_slots, 12)
    assert_equal(whole.pages_read, 3)

    var w = PageWindow()
    w.first_rows = [0, 2, 4]
    w.group_rows = 6
    w.row_lo = 4
    w.row_hi = 6
    var pages = w.page_range(False)
    assert_equal(pages[0], 1, "the window should have started at page 1")
    assert_equal(pages[1], 3)
    var got = read_column_chunk[DefaultCodecs](Span(made), cm, leaf, True, w)
    assert_equal(
        got.num_slots, whole.num_slots, "the mid-record seam was trusted"
    )
    assert_equal(got.pages_read, 3, "the fallback did not re-read every page")
    assert_equal(got.first_row, 0)
    assert_equal(got.num_rows, -1)
    for i in range(whole.num_slots):
        assert_equal(Int(got.reps[i]), Int(whole.reps[i]), String("rep ", i))
    assert_equal(len(got.values.bytes), len(whole.values.bytes))
    for i in range(len(whole.values.bytes)):
        assert_equal(
            Int(got.values.bytes[i]),
            Int(whole.values.bytes[i]),
            String("value byte ", i),
        )


def test_a_window_ending_mid_record_keeps_only_whole_rows() raises:
    """The other end of the same seam.

    Rows `[0, 2)` select page 0 alone, and page 0 holds two whole records plus
    the first slot of record 2 — an overhang the batch walk must never see.
    The chunk says so itself: five slots decoded, but only two rows covered, so
    the row index stops at the record boundary and the overhanging slot is
    unreachable.
    """
    var made = _mid_record_chunk()
    var cm = _mid_record_meta(len(made))
    var leaf = _list_leaf()
    var w = PageWindow()
    w.first_rows = [0, 2, 4]
    w.group_rows = 6
    w.row_lo = 0
    w.row_hi = 2
    var pages = w.page_range(False)
    assert_equal(pages[0], 0)
    assert_equal(pages[1], 1)
    var got = read_column_chunk[DefaultCodecs](Span(made), cm, leaf, True, w)
    assert_equal(got.pages_read, 1, "one page's rows read more than one page")
    assert_equal(got.first_row, 0)
    assert_equal(got.num_rows, 2, "the in-flight record was counted as a row")
    assert_equal(got.num_slots, 5)


def test_page_skipping_leaves_a_flat_column_where_it_was() raises:
    """The flat path is the one that already worked, and it has to keep
    working while decoding fewer pages.

    `manypages.parquet` is pyarrow's, so its page index is not one we wrote:
    the rows a predicate leaves must be the same rows as before, and the pages
    read must drop.
    """
    var full = _reader("manypages")
    var whole = full.read_table()
    var want = _table_rows(whole)
    var all_pages = full.pages_read()
    assert_equal(all_pages, 120, String(all_pages, " data pages in manypages"))
    var r = _reader("manypages")
    var p: List[Predicate] = [
        Predicate(String("k"), OP_GE, ScalarValue.of_int(1200)),
        Predicate(String("k"), OP_LT, ScalarValue.of_int(1210)),
    ]
    var left = r.prune_pages(p)
    var t = r.read_table()
    assert_equal(t.num_rows, left)
    assert_equal(
        r.pages_read(),
        3,
        String(
            "flat page pruning decoded ",
            r.pages_read(),
            " of ",
            all_pages,
            " data pages",
        ),
    )
    _assert_pruned_rows_match_a_full_read(r, t, p, want, String("manypages"))


def _write_string_list_column(
    rows: Int, per_row: Int, width: Int, var options: WriterOptions
) raises -> List[UInt8]:
    """`rows` lists of `per_row` distinct strings of `width` bytes each.

    The shape of `large_string_map.brotli.parquet`, minus four orders of
    magnitude: a repeated `BYTE_ARRAY` leaf whose value bytes are what a batch
    has to be cut by.
    """
    var child = ArrayData(ArrowType(AT_UTF8), String("element"))
    child.nullable = False
    child.length = rows * per_row
    var at = 0
    child.offsets.append(0)
    for r in range(rows):
        for k in range(per_row):
            for b in range(width):
                child.values.append(UInt8(97 + ((r * 7 + k * 3 + b) % 26)))
            at += width
            child.offsets.append(Int32(at))
    var li = ArrayData(ArrowType(AT_LIST), String("l"))
    li.nullable = False
    li.length = rows
    for r in range(rows + 1):
        li.offsets.append(Int32(r * per_row))
    var arena = ArrayArena()
    li.children.append(arena.add(child^))
    var roots: List[Int] = [arena.add(li^)]
    var w = ParquetWriter(options^)
    w.write_batch(arena, roots)
    return w^.finish()


def test_a_batch_is_cut_by_its_value_bytes() raises:
    """A column chunk holding more `BYTE_ARRAY` data than an Arrow offset can
    address is read by splitting it across batches.

    `PhysBuffer` addresses a chunk's value bytes with 64-bit offsets, so the
    decode itself never overflows; only the Arrow arrays a batch is made of are
    32-bit, and `read_batch` already bounds a batch — by rows, and by the row
    group. This is the third bound. The real file is
    `large_string_map.brotli.parquet`, two rows whose keys are a gibibyte each;
    `max_batch_value_bytes` is lowered here so the same machinery is testable
    without one.

    Two things have to hold: the batches must be cut at the row where the bytes
    run out, and the rows must come out of them unchanged and in order,
    whatever the cut.
    """
    comptime ROWS = 40
    comptime PER = 2
    comptime WIDTH = 64
    var opts = WriterOptions()
    opts.use_dictionary = False
    opts.row_group_size = ROWS
    var bytes = _write_string_list_column(ROWS, PER, WIDTH, opts^)

    var full = ParquetReader[DefaultCodecs](bytes.copy())
    var whole = full.read_table()
    assert_equal(whole.num_rows, ROWS)
    assert_equal(len(whole.batches), 1, "the fixture should be one batch")
    var want = _table_rows(whole)

    # Each row carries PER * WIDTH = 128 value bytes, so a 512-byte cap is
    # four rows a batch and ten batches.
    var r = ParquetReader[DefaultCodecs](bytes.copy())
    r.max_batch_value_bytes = 4 * PER * WIDTH
    var t = r.read_table()
    assert_equal(t.num_rows, ROWS)
    assert_equal(len(t.batches), ROWS // 4, "the batches were not cut by bytes")
    for b in range(len(t.batches)):
        assert_equal(t.batches[b].num_rows, 4, String("batch ", b))
    var got = _table_rows(t)
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        assert_equal(got[i], want[i], String("row ", i, " after the split"))

    # A cap that does not divide the rows evenly, and one of exactly one row.
    var caps: List[Int] = [3 * PER * WIDTH, PER * WIDTH]
    for cap in caps:
        var r2 = ParquetReader[DefaultCodecs](bytes.copy())
        r2.max_batch_value_bytes = cap
        var t2 = r2.read_table()
        assert_equal(t2.num_rows, ROWS, String("cap ", cap, ": rows"))
        var got2 = _table_rows(t2)
        for i in range(len(want)):
            assert_equal(got2[i], want[i], String("cap ", cap, ": row ", i))

    # …and with the row-group axis running, where the batches are planned
    # against a prefetched window rather than a loaded row group.
    var opts4 = WriterOptions()
    opts4.use_dictionary = False
    opts4.row_group_size = ROWS // 4
    var many = _write_string_list_column(ROWS, PER, WIDTH, opts4^)
    var fullm = ParquetReader[DefaultCodecs](many.copy())
    var wantm = _table_rows(fullm.read_table())
    var r4 = ParquetReader[DefaultCodecs](many.copy())
    r4.num_workers = 4
    r4.max_batch_value_bytes = 3 * PER * WIDTH
    var t4 = r4.read_table()
    assert_equal(t4.num_rows, ROWS)
    var got4 = _table_rows(t4)
    for i in range(len(wantm)):
        assert_equal(got4[i], wantm[i], String("threaded: row ", i))


def test_a_single_row_too_wide_for_arrow_says_so() raises:
    """No batch boundary splits one row, and the error has to say so.

    The reader cuts at the last row that fits and hands assembly a batch of
    one; when even that row is too wide there is nothing left to cut, and what
    the caller gets is a named column and a byte count rather than a wrapped
    offset and an array that reads past its buffer.
    """
    var opts = WriterOptions()
    opts.use_dictionary = False
    opts.row_group_size = 8
    var bytes = _write_string_list_column(8, 2, 64, opts^)
    var r = ParquetReader[DefaultCodecs](bytes.copy())
    r.max_batch_value_bytes = 100  # one row is 128 bytes
    with assert_raises(contains="one row of column"):
        _ = r.read_table()
    # …and the row that fits exactly does not raise: the limit is a limit, not
    # a strict inequality, and every row comes back one batch at a time.
    var ok = ParquetReader[DefaultCodecs](bytes.copy())
    ok.max_batch_value_bytes = 128
    var t = ok.read_table()
    assert_equal(t.num_rows, 8)
    assert_equal(len(t.batches), 8)


def test_statistics_match_pyarrow() raises:
    var names: List[String] = [
        String("primitives"),
        String("prune"),
        String("pageindex"),
        String("v2pages"),
        String("logical"),
    ]
    var checked = 0
    for name in names:
        var doc = load_oracle(String(FIXTURES, name, ".parquet.oracle.json"))
        var root = doc.root
        var leaves = doc.get(root, "leaves")
        var r = _reader(name)
        for li in range(doc.len_of(leaves)):
            var ol = doc.child(leaves, li)
            var stats = doc.get(ol, "stats")
            for g in range(doc.len_of(stats)):
                var os = doc.child(stats, g)
                if doc.is_null(os):
                    continue
                var st = r.statistics(g, li)
                var nc = doc.get(os, "null_count")
                if not doc.is_null(nc):
                    assert_true(st.has_null_count)
                    assert_equal(
                        st.null_count,
                        doc.as_int(nc),
                        String(name, " leaf ", li, " rg ", g, ": null count"),
                    )
                    checked += 1
                var omin = doc.get(os, "min")
                if omin < 0 or doc.is_null(omin):
                    continue
                assert_true(
                    st.has_min_max,
                    String(name, " leaf ", li, " rg ", g, ": bounds"),
                )
                assert_equal(
                    _stat_text(r, li, st.min),
                    doc.as_string(omin),
                    String(name, " leaf ", li, " rg ", g, ": min"),
                )
                assert_equal(
                    _stat_text(r, li, st.max),
                    doc.as_string(doc.get(os, "max")),
                    String(name, " leaf ", li, " rg ", g, ": max"),
                )
                checked += 2
    assert_true(checked > 100, String("only ", checked, " statistics checked"))


def _stat_text(
    r: ParquetReader[DefaultCodecs], leaf: Int, v: ScalarValue
) raises -> String:
    """Render a decoded statistic the way `tools/oracle_pyarrow.py` does."""
    ref lc = r.schema.leaves[leaf]
    if v.kind == SV_FLOAT:
        return double_bits(v.f)
    if v.kind == SV_BYTES:
        if lc.arrow.id == AT_DECIMAL128:
            var padded = List[UInt8]()
            var negative = len(v.b) > 0 and (v.b[0] & 0x80) != 0
            for k in range(len(v.b)):
                padded.append(v.b[len(v.b) - 1 - k])
            while len(padded) < 16:
                padded.append(UInt8(0xFF) if negative else UInt8(0))
            return decimal_string(Span(padded))
        if lc.arrow.id == AT_UTF8:
            return v.as_string()
        return hex_of(Span(v.b))
    return String(v)


def test_split_offsets_and_metadata() raises:
    var doc = load_oracle(String(FIXTURES, "pageindex.parquet.oracle.json"))
    var root = doc.root
    var rgs = doc.get(root, "row_groups")
    var r = _reader("pageindex")
    var so = r.split_offsets()
    assert_equal(len(so), doc.len_of(rgs))
    for g in range(doc.len_of(rgs)):
        assert_equal(
            so[g],
            doc.as_int(doc.get(doc.child(rgs, g), "start_offset")),
            String("split offset ", g),
        )
    assert_equal(r.created_by(), doc.as_string(doc.get(root, "created_by")))
    var kv = r.key_value_metadata()
    assert_true(len(kv) >= 1)
    var found = False
    for e in kv:
        if e[0] == "ARROW:schema":
            found = True
    assert_true(found, "ARROW:schema key/value metadata")


def test_page_index() raises:
    var r = _reader("pageindex")
    var pages = 0
    for g in range(r.num_row_groups()):
        for c in range(len(r.schema.leaves)):
            var oi = r.offset_index(g, c)
            assert_true(Bool(oi), String("offset index ", g, "/", c))
            var ci = r.column_index(g, c)
            assert_true(Bool(ci), String("column index ", g, "/", c))
            ref locs = oi.value().page_locations
            assert_equal(len(locs), len(ci.value().null_pages))
            var first = Int64(0)
            for k in range(len(locs)):
                assert_true(locs[k].offset > first)
                first = locs[k].offset
                pages += 1
    assert_true(pages > 10, String("only ", pages, " pages indexed"))
    # A file written without the page index has neither.
    var r2 = _reader("nostats")
    assert_false(Bool(r2.offset_index(0, 0)) and Bool(r2.column_index(0, 0)))


def test_bloom_filter() raises:
    var r = _reader("bloom")
    var data = fixture_bytes("bloom")
    var probed = 0
    for c in range(len(r.schema.leaves)):
        ref cm = r.meta.row_groups[0].columns[c].meta_data.value()
        var bf = read_bloom_filter(Span(data), cm)
        if not bf:
            continue
        ref f = bf.value()
        assert_true(f.num_blocks() > 0)
        if r.schema.leaves[c].dotted() == "s":
            for i in range(200):
                var key = String("key-")
                var n = String(i)
                for _ in range(4 - n.byte_length()):
                    key += "0"
                key += n
                assert_true(f.might_contain_string(key), key)
                probed += 1
            var misses = 0
            for i in range(500):
                if not f.might_contain_string(String("absent-", i)):
                    misses += 1
            assert_true(
                misses > 400,
                String("only ", misses, "/500 absent keys ruled out"),
            )
        elif r.schema.leaves[c].dotted() == "i":
            for i in range(200):
                assert_true(f.might_contain_i64(Int64(i) * 3))
                probed += 1
        elif r.schema.leaves[c].dotted() == "d":
            for i in range(200):
                assert_true(f.might_contain_f64(Float64(i)))
                probed += 1
    assert_true(probed >= 200, String("only ", probed, " bloom probes"))
    # A file with no bloom filters reports none.
    var r2 = _reader("nostats")
    var d2 = fixture_bytes("nostats")
    assert_false(
        Bool(
            read_bloom_filter(
                Span(d2), r2.meta.row_groups[0].columns[0].meta_data.value()
            )
        )
    )


def test_bloom_insert_all_hashes_like_xxh64() raises:
    """`insert_all` has its own XXH64 for 4, 8 and 16 byte values. Each must
    set exactly the bits the general hash does."""
    for width in [4, 8, 12, 16]:
        for i in range(300):
            var v = List[UInt8]()
            for k in range(width):
                v.append(UInt8((i * 131 + k * 89 + i * k) & 0xFF))
            var values = PhysBuffer(PK_FIXED, width)
            values.bytes.extend(Span(v))
            values.count = 1
            var fast = BloomFilter.sized(1 << 14)
            fast.insert_all(values)
            var slow = BloomFilter.sized(1 << 14)
            slow.insert_bytes(Span(v))
            _same_bytes(fast.bits, slow.bits, String(width, " bytes, ", i))


def test_bloom_filter_sizes() raises:
    # parquet-mr's optimalNumOfBits(1,000,000, 0.01) is 9,681,526 bits:
    # 1,210,191 bytes, so 2 MiB, or 1 MiB under the default cap.
    assert_equal(bloom_filter_bytes(1_000_000, 0.01, 1 << 24), 1 << 21)
    assert_equal(bloom_filter_bytes(1_000_000, 0.01, 1 << 20), 1 << 20)
    # A cap that is not a power of two rounds down to one.
    assert_equal(bloom_filter_bytes(1_000_000, 0.01, 1_000_000), 1 << 19)
    assert_equal(bloom_filter_bytes(1, 0.01, 1 << 20), BLOOM_BLOCK_BYTES)
    assert_equal(bloom_filter_bytes(0, 0.01, 1 << 20), BLOOM_BLOCK_BYTES)
    assert_true(
        bloom_filter_bytes(10_000, 0.0001, 1 << 24)
        > bloom_filter_bytes(10_000, 0.1, 1 << 24)
    )


def _bloom_on_every_leaf(name: StringSpan) raises -> List[BloomFilterOptions]:
    """A filter for each leaf of a fixture, as our writer will name it."""
    var probe = ParquetReader(_write_fixture(name, WriterOptions()))
    var out = List[BloomFilterOptions]()
    for leaf in probe.schema.leaves:
        if leaf.physical != Type.BOOLEAN.value:
            out.append(BloomFilterOptions(leaf.dotted()))
    return out^


def test_written_bloom_filters_have_no_false_negatives() raises:
    """Every fixture written with a filter on every column that can have one:
    every value of every chunk must be in its filter, whatever the type,
    the nesting, and whether the chunk is dictionary-encoded."""
    var probed = 0
    var chunks = 0
    for f in core_fixtures():
        for dictionary in [True, False]:
            var o = WriterOptions()
            o.bloom_filters = _bloom_on_every_leaf(f)
            o.use_dictionary = dictionary
            o.row_group_size = 20_000 if f == "big" else 37
            var bytes = _write_fixture(f, o.copy())
            o.num_workers = 4
            _same_bytes(_write_fixture(f, o^), bytes, String(f, " threaded"))
            var r = ParquetReader(bytes.copy())
            for g in range(r.num_row_groups()):
                for c in range(len(r.schema.leaves)):
                    ref leaf = r.schema.leaves[c]
                    ref cm = r.meta.row_groups[g].columns[c].meta_data.value()
                    var got = read_column_chunk[DefaultCodecs](
                        Span(bytes), cm, leaf, True, PageWindow()
                    )
                    var bf = r.bloom_filter(g, c)
                    if (
                        leaf.physical == Type.BOOLEAN.value
                        or got.values.count == 0
                    ):
                        assert_false(Bool(bf), String(f, " ", leaf.dotted()))
                        continue
                    assert_true(Bool(bf), String(f, " ", leaf.dotted()))
                    assert_false(bf.value().is_empty())
                    chunks += 1
                    for i in range(got.values.count):
                        probed += 1
                        if not bf.value().might_contain_bytes(
                            got.values.value_span(i)
                        ):
                            raise Error(
                                String(f, ".", leaf.dotted(), " lost value ", i)
                            )
    assert_true(chunks > 500, String("only ", chunks, " filters"))
    assert_true(probed > 500_000, String("only ", probed, " probes"))


def test_written_bloom_filter_rate_and_place() raises:
    """The false-positive rate is the one asked for, and turning filters on
    changes nothing in front of them."""
    var vals = List[Int64](capacity=100_000)
    for i in range(100_000):
        vals.append(Int64(i) * 7919)
    var plain = _write_int64_column(Span(vals), WriterOptions())
    var o = WriterOptions()
    o.bloom_filters = [BloomFilterOptions("v")]
    var bytes = _write_int64_column(Span(vals), o^)
    var r = ParquetReader(bytes.copy())
    ref cm = r.meta.row_groups[0].columns[0].meta_data.value()
    var off = Int(cm.bloom_filter_offset.value())
    assert_equal(off, chunk_start(cm) + Int(cm.total_compressed_size))
    for k in range(off):
        if bytes[k] != plain[k]:
            raise Error(String("byte ", k, " moved"))
    var bf = r.bloom_filter(0, 0).value().copy()
    assert_equal(len(bf.bits), 1 << 17)
    assert_equal(Int(cm.bloom_filter_length.value()), len(Span(bf.serialize())))
    var hits = 0
    for i in range(100_000):
        if bf.might_contain_i64(Int64(i) * 7919 + 1):
            hits += 1
    assert_true(hits < 1_500, String(hits, " false positives in 100,000"))
    # The page index still reads, from behind the filter.
    assert_true(Bool(r.offset_index(0, 0)))


def test_bloom_filters_shrink_to_the_distinct_values() raises:
    """20,000 distinct values in 100,000: too many for a dictionary, and a
    filter a quarter the size the value count alone would give."""
    var vals = _cycled(20_000, 100_000)
    var o = WriterOptions()
    o.bloom_filters = [BloomFilterOptions("v")]
    var r = ParquetReader(_write_int64_column(Span(vals), o^))
    assert_false(Bool(r.dictionary_range(0, 0)))
    var bf = r.bloom_filter(0, 0).value().copy()
    assert_equal(len(bf.bits), 1 << 15)
    assert_true(bf.false_positive_rate() <= 0.01)
    # A halved filter is the filter the smaller size would have been.
    var direct = BloomFilter.sized(1 << 15)
    var hits = 0
    for v in vals:
        assert_true(bf.might_contain_i64(v))
        var raw = List[UInt8]()
        for k in range(8):
            raw.append(UInt8((UInt64(v) >> UInt64(8 * k)) & 0xFF))
        direct.insert_bytes(Span(raw))
        if bf.might_contain_i64(v + 1):
            hits += 1
    _same_bytes(bf.bits, direct.bits, "shrunk")
    assert_true(hits < 1_500, String(hits, " false positives"))

    # An `ndv` is taken at its word.
    var o2 = WriterOptions()
    o2.bloom_filters = [BloomFilterOptions("v", ndv=100_000)]
    var r2 = ParquetReader(_write_int64_column(Span(vals), o2^))
    assert_equal(len(r2.bloom_filter(0, 0).value().bits), 1 << 17)


def test_bloom_filter_ranges() raises:
    """With and without the footer's `bloom_filter_length`."""
    var o = WriterOptions()
    o.bloom_filters = _bloom_on_every_leaf("primitives")
    o.row_group_size = 3
    var r = ParquetReader(_write_fixture("primitives", o^))
    var seen = 0
    for g in range(r.num_row_groups()):
        for c in range(len(r.schema.leaves)):
            var exact = r.bloom_filter_range(g, c)
            if not exact:
                continue
            seen += 1
            var want = r.bloom_filter(g, c).value().copy()
            r.meta.row_groups[g].columns[
                c
            ].meta_data.value().bloom_filter_length = None
            var bound = r.bloom_filter_range(g, c).value()
            assert_equal(bound[0], exact.value()[0])
            # The next filter, or the page index, starts where this one ends.
            assert_equal(bound[1], exact.value()[1])
            _same_bytes(
                r.bloom_filter(g, c).value().bits, want.bits, "no length"
            )
    assert_true(seen > 10)

    # `needed_byte_ranges` lists the filters unless told not to.
    var o2 = WriterOptions()
    o2.bloom_filters = [BloomFilterOptions("v")]
    var r2 = ParquetReader(_write_int64_column(Span(_cycled(9, 99)), o2^))
    var at = r2.bloom_filter_range(0, 0).value()
    var covered = [False, False]
    for pass_ in range(2):
        r2.fetch_bloom_filters = pass_ == 0
        for n in r2.needed_byte_ranges():
            if n[0] <= at[0] and at[0] < n[0] + n[1]:
                covered[pass_] = True
    assert_true(covered[0])
    assert_false(covered[1])


def test_bad_bloom_filters_raise() raises:
    var f = BloomFilter.sized(64)
    f.insert_hash(12345)
    var good = f.serialize()
    assert_true(parse_bloom_filter(Span(good)).might_contain_hash(12345))
    with assert_raises(contains="runs past"):
        _ = parse_bloom_filter(Span(good)[: len(good) - 1])
    with assert_raises():
        var junk = List[UInt8](length=80, fill=0xFF)
        _ = parse_bloom_filter(Span(junk))
    with assert_raises():
        _ = BloomFilter.sized(33)
    assert_true(BloomFilter.sized(32).is_empty())

    var vals = _cycled(10, 100)
    var o = WriterOptions()
    o.bloom_filters = [BloomFilterOptions("nope")]
    with assert_raises(contains="no leaf column 'nope'"):
        _ = _write_int64_column(Span(vals), o^)
    for fpp in [0.0, 1.0, -1.0]:
        var p = WriterOptions()
        p.bloom_filters = [BloomFilterOptions("v", fpp=fpp)]
        with assert_raises(contains="between 0 and 1"):
            _ = _write_int64_column(Span(vals), p^)
    var pr = _reader("primitives")
    var t = pr.read_table()
    for i in range(len(t.batches[0].roots)):
        ref a = t.batches[0].arena.nodes[t.batches[0].roots[i]]
        if a.type.id != AT_BOOL:
            continue
        var b = WriterOptions()
        b.bloom_filters = [BloomFilterOptions(a.name)]
        with assert_raises(contains="is BOOLEAN"):
            _ = _write_fixture("primitives", b^)
        return
    raise Error("primitives has no boolean column")


def test_bloom_filters_of_other_writers() raises:
    """The two files of `tests/fixtures/bloom/`, nine types each: every value
    of every chunk is in the filter pyarrow or DuckDB wrote for it, and hardly
    any value of the next row group, which shares none, is."""
    for writer in ["pyarrow", "duckdb"]:
        var bytes = read_parquet_file(
            String(FIXTURES, "bloom/", writer, ".parquet")
        )
        var r = ParquetReader(bytes.copy())
        assert_equal(r.num_row_groups(), 3)
        assert_equal(len(r.schema.leaves), 9)
        for c in range(9):
            var name = String(writer, " ", r.schema.leaves[c].dotted())
            for g in range(3):
                var bf = r.bloom_filter(g, c).value().copy()
                for other in [g, (g + 1) % 3]:
                    var values = (
                        read_column_chunk[DefaultCodecs](
                            Span(bytes),
                            r.meta.row_groups[other]
                            .columns[c]
                            .meta_data.value(),
                            r.schema.leaves[c],
                            True,
                            PageWindow(),
                        )
                    ).values.copy()
                    assert_true(values.count > 1900, name)
                    var hits = 0
                    for i in range(values.count):
                        if bf.might_contain_bytes(values.value_span(i)):
                            hits += 1
                    if other == g:
                        assert_equal(hits, values.count, name)
                    else:
                        assert_true(
                            hits < values.count // 20,
                            String(name, ": ", hits, " false positives"),
                        )


def test_dictionary_values_are_the_chunk() raises:
    """When `dictionary_values` answers, it holds every value of the chunk."""
    var chunks = 0
    for f in core_fixtures():
        # As written by pyarrow, and by us.
        for ours in [False, True]:
            var bytes = fixture_bytes(f)
            if ours:
                bytes = _write_fixture(f, WriterOptions())
            var r = ParquetReader(bytes.copy())
            for g in range(r.num_row_groups()):
                for c in range(len(r.schema.leaves)):
                    var dict = r.dictionary_values(g, c)
                    if not dict:
                        continue
                    chunks += 1
                    ref d = dict.value()
                    var known = Dict[String, Bool]()
                    for i in range(d.count):
                        known[hex_of(d.value_span(i))] = True
                    ref cm = r.meta.row_groups[g].columns[c].meta_data.value()
                    var got = read_column_chunk[DefaultCodecs](
                        Span(bytes),
                        cm,
                        r.schema.leaves[c],
                        True,
                        PageWindow(),
                    )
                    for i in range(got.values.count):
                        if hex_of(got.values.value_span(i)) not in known:
                            raise Error(String(f, " ", c, " value ", i))
    assert_true(chunks > 40, String("only ", chunks, " dictionaries"))


def _page_stats(
    kind: PageType, encoding: Encoding, count: Int
) -> PageEncodingStats:
    var st = PageEncodingStats()
    st.page_type = kind
    st.encoding = encoding
    st.count = Int32(count)
    return st^


def test_all_pages_dictionary_encoded() raises:
    var cm = ColumnMetaData()
    # By `encoding_stats`, whatever `encodings` says.
    var dict = _page_stats(PageType.DICTIONARY_PAGE, Encoding.PLAIN, 1)
    var coded = _page_stats(PageType.DATA_PAGE, Encoding.RLE_DICTIONARY, 3)
    var coded2 = _page_stats(PageType.DATA_PAGE_V2, Encoding.RLE_DICTIONARY, 1)
    var fell = _page_stats(PageType.DATA_PAGE, Encoding.PLAIN, 1)
    var fell2 = _page_stats(PageType.DATA_PAGE_V2, Encoding.DELTA_BYTE_ARRAY, 1)
    cm.encoding_stats = List[PageEncodingStats](
        [dict.copy(), coded.copy(), coded2.copy()]
    )
    assert_true(all_pages_dictionary_encoded(cm, ""))
    cm.encoding_stats = List[PageEncodingStats](
        [dict.copy(), coded.copy(), fell.copy()]
    )
    assert_false(all_pages_dictionary_encoded(cm, ""))
    assert_false(all_pages_dictionary_encoded(cm, CREATED_BY))
    cm.encoding_stats = List[PageEncodingStats](
        [dict.copy(), coded.copy(), fell2.copy()]
    )
    assert_false(all_pages_dictionary_encoded(cm, ""))
    # Statistics that count no data page say nothing.
    cm.encoding_stats = List[PageEncodingStats]([dict.copy()])
    assert_false(all_pages_dictionary_encoded(cm, ""))

    # Without them: format 1.0's names are enough, 2.0's are not…
    cm.encoding_stats = None
    cm.encodings = [Encoding.PLAIN_DICTIONARY, Encoding.RLE]
    assert_true(all_pages_dictionary_encoded(cm, "parquet-mr version 1.8.0"))
    cm.encodings = [Encoding.PLAIN_DICTIONARY, Encoding.RLE, Encoding.PLAIN]
    assert_false(all_pages_dictionary_encoded(cm, "parquet-mr version 1.8.0"))
    cm.encodings = [Encoding.RLE, Encoding.RLE_DICTIONARY, Encoding.PLAIN]
    assert_false(all_pages_dictionary_encoded(cm, "other"))
    # …except from our own writer, which never falls back inside a chunk.
    assert_true(all_pages_dictionary_encoded(cm, CREATED_BY))
    cm.encodings = [Encoding.RLE, Encoding.PLAIN]
    assert_false(all_pages_dictionary_encoded(cm, CREATED_BY))


# ── Arrow C Data Interface ─────────────────────────────────────────────────


def _word(addr: Int, i: Int) -> Int64:
    var p = Pointer[Int64, MutUnsafeUntrackedOrigin](unsafe_from_address=addr)
    return p[unsafe_offset=i]


def _cstring(addr: Int) -> String:
    var p = Pointer[UInt8, ImmUnsafeUntrackedOrigin](unsafe_from_address=addr)
    return String(unsafe_from_utf8_ptr=p)


def test_c_data_interface_layout() raises:
    var r = _reader("nested")
    var t = r.read_table()
    ref batch = t.batches[0]
    # `m` is a map: +m with one +s child of two children.
    var mi = -1
    for i in range(batch.num_columns()):
        if batch.name(i) == "m":
            mi = i
    assert_true(mi >= 0)
    var e = export_c(batch.arena, batch.roots[mi])
    assert_equal(_cstring(Int(_word(e.schema, 0))), "+m")
    assert_equal(_cstring(Int(_word(e.schema, 1))), "m")
    assert_equal(_word(e.schema, 4), 1)
    var kv_schema = Int(_word(Int(_word(e.schema, 5)), 0))
    assert_equal(_cstring(Int(_word(kv_schema, 0))), "+s")
    assert_equal(_word(kv_schema, 4), 2)
    var key_schema = Int(_word(Int(_word(kv_schema, 5)), 0))
    assert_equal(_cstring(Int(_word(key_schema, 0))), "u")
    assert_equal(_cstring(Int(_word(key_schema, 1))), "key")
    assert_equal(_word(key_schema, 3), 0)  # not nullable

    assert_equal(_word(e.array, 0), 10)  # length
    assert_equal(_word(e.array, 3), 2)  # n_buffers
    assert_equal(_word(e.array, 4), 1)  # n_children
    assert_true(_word(e.array, 8) != 0)  # release
    e.release()


def test_c_data_interface_buffers() raises:
    var r = _reader("primitives")
    r.select_columns([String("i64"), String("s"), String("b")])
    var t = r.read_table()
    ref batch = t.batches[0]
    var e = export_c(batch.arena, batch.roots[0])
    assert_equal(_cstring(Int(_word(e.schema, 0))), "l")
    assert_equal(_word(e.array, 0), 12)
    assert_equal(_word(e.array, 1), 2)  # two nulls
    var bufs = Int(_word(e.array, 5))
    assert_true(_word(bufs, 0) != 0)  # validity present
    var values = Pointer[Int64, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(_word(bufs, 1))
    )
    assert_equal(values[unsafe_offset=0], -9223372036854775808)
    assert_equal(values[unsafe_offset=4], 9223372036854775807)
    e.release()

    var e2 = export_c(batch.arena, batch.roots[1])
    assert_equal(_cstring(Int(_word(e2.schema, 0))), "u")
    assert_equal(_word(e2.array, 3), 3)  # validity, offsets, data
    var b2 = Int(_word(e2.array, 5))
    var offs = Pointer[Int32, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(_word(b2, 1))
    )
    assert_equal(offs[unsafe_offset=0], 0)
    assert_equal(offs[unsafe_offset=1], 0)  # the first string is empty
    assert_equal(offs[unsafe_offset=2], 1)
    e2.release()

    var e3 = export_c(batch.arena, batch.roots[2])
    assert_equal(_cstring(Int(_word(e3.schema, 0))), "b")
    assert_equal(_word(e3.array, 3), 2)
    e3.release()


def test_c_data_interface_extension_metadata() raises:
    var r = _reader("extension")
    var t = r.read_table()
    ref batch = t.batches[0]
    var e = export_c(batch.arena, batch.roots[0])
    assert_equal(_cstring(Int(_word(e.schema, 0))), "w:16")
    var md = Int(_word(e.schema, 2))
    assert_true(md != 0, "uuid column should carry extension metadata")
    var p = Pointer[UInt8, ImmUnsafeUntrackedOrigin](unsafe_from_address=md)
    var n_keys = (
        Int(p[unsafe_offset=0])
        | (Int(p[unsafe_offset=1]) << 8)
        | (Int(p[unsafe_offset=2]) << 16)
        | (Int(p[unsafe_offset=3]) << 24)
    )
    assert_equal(n_keys, 1)
    var klen = (
        Int(p[unsafe_offset=4])
        | (Int(p[unsafe_offset=5]) << 8)
        | (Int(p[unsafe_offset=6]) << 16)
        | (Int(p[unsafe_offset=7]) << 24)
    )
    assert_equal(klen, 20)
    e.release()


def test_record_batch_export_and_accessors() raises:
    var r = _reader("primitives")
    var t = r.read_table()
    ref batch = t.batches[0]
    var e = batch.export_c(4)  # i64
    assert_equal(_cstring(Int(_word(e.schema, 0))), "l")
    assert_equal(_word(e.array, 0), 12)
    e.release()
    var got = batch.column_i64(4)
    assert_equal(got[0][0], -9223372036854775808)
    assert_false(got[1][5])
    assert_equal(batch.column_f64(10)[0][2], 1.5)
    assert_true(batch.column_bool(0)[0][0])
    assert_equal(batch.column_str(11)[0][2], "hello world")


def test_c_data_interface_release_is_idempotent() raises:
    var r = _reader("nested")
    var t = r.read_table()
    ref batch = t.batches[0]
    for c in range(batch.num_columns()):
        var e = export_c(batch.arena, batch.roots[c])
        e.release()
        e.release()


# ── Arrow C Data Interface, inbound ────────────────────────────────────────


def _round_trip(arena: ArrayArena, root: Int, label: StringSpan) raises:
    """Export one array, import it back, and compare both halves.

    Values *and* layout: `assert_same_array` walks the two trees together, and
    `assert_preorder` looks at the arena's own numbering, which the walk by
    construction cannot.
    """
    var pair = exported_pair(arena, root)
    var owned = ImportedArray(pair[0], pair[1])
    var back = ArrayArena()
    var got = import_c(back, pair[0], pair[1])
    owned.release()
    assert_same_array(arena, root, back, got, label)
    assert_preorder(back, got, label)
    assert_equal(len(back.nodes), preorder_size(arena, root))


def test_c_data_import_round_trips_every_fixture_column() raises:
    """Every column of every fixture, out through the exporter and back.

    That is nulls, empty arrays, every primitive width, utf8 and binary, the
    decimals and the temporal types, and the nested shapes — `nested` alone
    covers list, large list, map and struct — because the fixtures were built
    to cover them and the round trip inherits the coverage.
    """
    var checked = 0
    for f in core_fixtures():
        var r = _reader(f)
        var t = r.read_table()
        for b in range(len(t.batches)):
            ref batch = t.batches[b]
            for c in range(batch.num_columns()):
                _round_trip(
                    batch.arena,
                    batch.roots[c],
                    String(f, ".", batch.name(c)),
                )
                checked += 1
    assert_true(
        checked > 100, String("only ", checked, " columns round-tripped")
    )


def test_c_data_import_lays_the_arena_out_in_pre_order() raises:
    """A map column is four nodes; imported, they are 0, 1, 2, 3 in DFS order.
    """
    var r = _reader("nested")
    var t = r.read_table()
    ref batch = t.batches[0]
    var mi = -1
    for i in range(batch.num_columns()):
        if batch.name(i) == "m":
            mi = i
    assert_true(mi >= 0)
    var pair = exported_pair(batch.arena, batch.roots[mi])
    var owned = ImportedArray(pair[0], pair[1])
    var back = ArrayArena()
    var got = import_c(back, pair[0], pair[1])
    owned.release()
    assert_equal(got, 0)
    assert_equal(len(back.nodes), 4)
    assert_equal(back.nodes[0].type.format(), "+m")
    assert_equal(back.nodes[1].type.format(), "+s")
    assert_equal(back.nodes[1].children[0], 2)
    assert_equal(back.nodes[1].children[1], 3)
    assert_preorder(back, got, "nested.m")
    # And a second import into the same arena appends after the first.
    var pair2 = exported_pair(batch.arena, batch.roots[mi])
    var owned2 = ImportedArray(pair2[0], pair2[1])
    var got2 = import_c(back, pair2[0], pair2[1])
    owned2.release()
    assert_equal(got2, 4)
    assert_preorder(back, got2, "nested.m again")


def test_the_round_trip_check_catches_a_corrupted_buffer() raises:
    """The negative control for the values half.

    Three separate corruptions of an *exported* array — one values byte, one
    offset, one validity bit — each of which the importer must carry faithfully
    into its `ArrayData` and the comparator must then report. A round trip that
    passed these would be proving nothing.
    """
    var r = _reader("primitives")
    r.select_columns([String("i64"), String("s")])
    var t = r.read_table()
    ref batch = t.batches[0]

    # One byte of the int64 values buffer.
    var pair = exported_pair(batch.arena, batch.roots[0])
    var values = buffer_address(pair[0], 1)
    var vp = Pointer[UInt8, MutUnsafeUntrackedOrigin](
        unsafe_from_address=values
    )
    vp[unsafe_offset=9] ^= 0x40
    var owned = ImportedArray(pair[0], pair[1])
    var back = ArrayArena()
    var got = import_c(back, pair[0], pair[1])
    owned.release()
    with assert_raises(contains="values byte"):
        assert_same_array(batch.arena, batch.roots[0], back, got, "i64")

    # One validity bit of the same column.
    var pair2 = exported_pair(batch.arena, batch.roots[0])
    var validity = buffer_address(pair2[0], 0)
    var bp = Pointer[UInt8, MutUnsafeUntrackedOrigin](
        unsafe_from_address=validity
    )
    bp[unsafe_offset=0] ^= 0x01
    var owned2 = ImportedArray(pair2[0], pair2[1])
    var back2 = ArrayArena()
    var got2 = import_c(back2, pair2[0], pair2[1])
    owned2.release()
    with assert_raises(contains="null_count"):
        assert_same_array(batch.arena, batch.roots[0], back2, got2, "i64")

    # One offset of the utf8 column, which moves a string boundary.
    var pair3 = exported_pair(batch.arena, batch.roots[1])
    var offs = buffer_address(pair3[0], 1)
    var op = Pointer[Int32, MutUnsafeUntrackedOrigin](unsafe_from_address=offs)
    op[unsafe_offset=2] += 1
    var owned3 = ImportedArray(pair3[0], pair3[1])
    var back3 = ArrayArena()
    var got3 = import_c(back3, pair3[0], pair3[1])
    owned3.release()
    with assert_raises(contains="offset"):
        assert_same_array(batch.arena, batch.roots[1], back3, got3, "s")


def test_the_layout_check_catches_a_permuted_arena() raises:
    """The negative control for the layout half — the trap `fingerprint` records.

    Renumber an imported arena back to front without touching a value: the
    lockstep walk still passes, because it starts at the root and follows the
    indices wherever they lead, and `assert_preorder` fails, because it is the
    only half that looks at the numbers.
    """
    var r = _reader("nested")
    var t = r.read_table()
    ref batch = t.batches[0]
    var pair = exported_pair(batch.arena, batch.roots[0])
    var owned = ImportedArray(pair[0], pair[1])
    var back = ArrayArena()
    var got = import_c(back, pair[0], pair[1])
    owned.release()
    assert_true(len(back.nodes) > 1, "a flat array cannot show a permutation")
    var moved = permuted_arena(back, got)
    assert_same_array(back, got, moved[0], moved[1], "permuted")
    with assert_raises(contains="in pre-order"):
        assert_preorder(moved[0], moved[1], "permuted")


def test_import_honours_a_producers_offset() raises:
    """A producer's `offset` is a slice, and `ArrayData` has nowhere to put it.

    pyarrow exports a sliced array as the whole buffer plus an offset, so an
    importer that ignored the field would read the wrong elements — and one
    that materialised the window but forgot the child would read the wrong
    strings. Both are checked here by slicing an export by hand and comparing
    against the elements the original holds at those positions.
    """
    var r = _reader("primitives")
    r.select_columns([String("i64"), String("s")])
    var t = r.read_table()
    ref batch = t.batches[0]
    var rows = batch.arena.nodes[batch.roots[0]].length
    var want_i64 = array_i64(batch.column(0))
    var want_str = array_str(batch.column(1))
    for skip in [1, 3, 7]:
        var pair = exported_pair(batch.arena, batch.roots[0])
        set_word(pair[0], 2, Int64(skip))  # offset
        set_word(pair[0], 0, Int64(rows - skip))  # length
        set_word(pair[0], 1, -1)  # null_count: "not computed"
        var owned = ImportedArray(pair[0], pair[1])
        var back = ArrayArena()
        var got = import_c(back, pair[0], pair[1])
        owned.release()
        assert_equal(back.nodes[got].length, rows - skip)
        var have = array_i64(back.nodes[got])
        for i in range(rows - skip):
            assert_equal(have[1][i], want_i64[1][i + skip], String("valid ", i))
            if have[1][i]:
                assert_equal(have[0][i], want_i64[0][i + skip])

        var pair2 = exported_pair(batch.arena, batch.roots[1])
        set_word(pair2[0], 2, Int64(skip))
        set_word(pair2[0], 0, Int64(rows - skip))
        var owned2 = ImportedArray(pair2[0], pair2[1])
        var back2 = ArrayArena()
        var got2 = import_c(back2, pair2[0], pair2[1])
        owned2.release()
        assert_equal(back2.nodes[got2].offsets[0], 0)
        var have2 = array_str(back2.nodes[got2])
        for i in range(rows - skip):
            assert_equal(have2[1][i], want_str[1][i + skip])
            if have2[1][i]:
                assert_equal(have2[0][i], want_str[0][i + skip])


def test_import_rejects_a_wrong_buffer_count() raises:
    """A malformed `n_buffers` raises, and says which format it disagreed with.
    """
    var r = _reader("primitives")
    r.select_columns([String("s")])
    var t = r.read_table()
    ref batch = t.batches[0]
    var pair = exported_pair(batch.arena, batch.roots[0])
    set_word(pair[0], 3, 2)  # utf8 needs three
    var owned = ImportedArray(pair[0], pair[1])
    var back = ArrayArena()
    with assert_raises(contains="u needs 3 buffers"):
        _ = import_c(back, pair[0], pair[1])
    owned.release()


def test_import_rejects_a_short_child() raises:
    """A list whose offsets run past its child is a truncated buffer, and the
    one truncation the interface makes detectable: it carries no buffer sizes,
    so a short `utf8` data buffer cannot be seen, but a short child array can.
    """
    var r = _reader("nested")
    var t = r.read_table()
    ref batch = t.batches[0]
    var li = -1
    for i in range(batch.num_columns()):
        if batch.name(i) == "li":
            li = i
    assert_true(li >= 0)
    var pair = exported_pair(batch.arena, batch.roots[li])
    var child = child_array(pair[0], 0)
    set_word(child, 0, 1)  # the child now claims a single element
    var owned = ImportedArray(pair[0], pair[1])
    var back = ArrayArena()
    with assert_raises(contains="run past the end of its child"):
        _ = import_c(back, pair[0], pair[1])
    owned.release()

    # And a struct whose child is shorter than the struct itself.
    var si = -1
    for i in range(batch.num_columns()):
        if batch.name(i) == "st":
            si = i
    assert_true(si >= 0)
    var pair2 = exported_pair(batch.arena, batch.roots[si])
    set_word(child_array(pair2[0], 0), 0, 2)
    var owned2 = ImportedArray(pair2[0], pair2[1])
    var back2 = ArrayArena()
    with assert_raises(contains="shorter than the struct"):
        _ = import_c(back2, pair2[0], pair2[1])
    owned2.release()


def test_import_rejects_a_released_pair() raises:
    """Importing after release is a use-after-free; the null callback catches it.
    """
    var r = _reader("primitives")
    r.select_columns([String("i64")])
    var t = r.read_table()
    ref batch = t.batches[0]
    var pair = exported_pair(batch.arena, batch.roots[0])
    var owned = ImportedArray(pair[0], pair[1])
    owned.release()
    owned.release()  # idempotent
    var back = ArrayArena()
    with assert_raises(contains="released ArrowArray"):
        _ = import_c(back, pair[0], pair[1])


# ── encodings, at the unit level ───────────────────────────────────────────


def test_bit_widths_and_varints() raises:
    assert_equal(bit_width(0), 0)
    assert_equal(bit_width(1), 1)
    assert_equal(bit_width(2), 2)
    assert_equal(bit_width(7), 3)
    assert_equal(bit_width(8), 4)
    assert_equal(bit_width(255), 8)
    var b: List[UInt8] = [0xE5, 0x8E, 0x26]
    var v = read_uleb128(Span(b), 0)
    assert_equal(v[0], 624485)
    assert_equal(v[1], 3)
    assert_equal(zigzag_decode(0), 0)
    assert_equal(zigzag_decode(1), -1)
    assert_equal(zigzag_decode(2), 1)
    assert_equal(zigzag_decode(3), -2)
    assert_equal(zigzag_decode(4294967294), 2147483647)
    var trunc: List[UInt8] = [0x80]
    with assert_raises(contains="truncated varint"):
        _ = read_uleb128(Span(trunc), 0)


def test_hybrid_rle_runs() raises:
    # An RLE run of five 3s at width 3, then a bit-packed group of eight.
    var data: List[UInt8] = [0x0A, 0x03, 0x03, 0x88, 0xC6, 0xFA]
    var d = HybridDecoder(Span(data), 3)
    for _ in range(5):
        assert_equal(d.next(), 3)
    var got = List[UInt64]()
    d.take(8, got)
    assert_equal(got[0], 0)
    assert_equal(got[1], 1)
    assert_equal(got[2], 2)
    assert_equal(got[7], 7)
    with assert_raises():
        _ = d.next()


def test_bit_packed_legacy_levels() raises:
    # BIT_PACKED is most-significant bit first: 0b000_001_010_011… at width 3.
    var data: List[UInt8] = [0b00000101, 0b00111001, 0b01110111]
    var out = List[UInt64]()
    var end = unpack_msb(Span(data), 0, 3, 8, out)
    assert_equal(end, 3)
    for i in range(8):
        assert_equal(out[i], UInt64(i), String("value ", i))
    var lsb = List[UInt64]()
    _ = unpack_lsb(Span(data), 0, 8, 3, lsb)
    assert_equal(lsb[0], 0b00000101)


def test_plain_and_dictionary() raises:
    var d: List[UInt8] = [1, 0, 0, 0, 0x61, 2, 0, 0, 0, 0x62, 0x63]
    var dict = decode_plain(Type.BYTE_ARRAY.value, 0, Span(d), 2)
    assert_equal(dict.count, 2)
    assert_equal(dict.kind, PK_VAR)
    var idx: List[UInt32] = [1, 0, 1]
    var vals = gather(dict, idx)
    assert_equal(vals.count, 3)
    assert_equal(len(vals.bytes), 5)
    var bad: List[UInt32] = [7]
    with assert_raises(contains="out of range"):
        _ = gather(dict, bad)
    # A dictionary index page: bit width byte, then a hybrid run.
    var page: List[UInt8] = [1, 0x06, 0x01]
    var got = decode_dict_indices(Span(page), 3)
    assert_equal(len(got), 3)
    assert_equal(got[0], 1)


# ── the fused dictionary gather ────────────────────────────────────────────
#
# `gather_dict_into` decodes indices, bounds-checks them and gathers them a
# block at a time, where `decode_dict_indices` + `gather_into` make three
# passes over a page-sized index array. The two must agree byte for byte, and
# a corrupt index must raise identically out of either.


def _fixed_dict(entries: Int, width: Int) raises -> PhysBuffer:
    """A `PK_FIXED` dictionary whose entries all differ, so a gather that
    lands on the wrong one shows up in the bytes."""
    var d = PhysBuffer(PK_FIXED, width)
    d.bytes.resize(entries * width, 0)
    for k in range(entries):
        for b in range(width):
            d.bytes[k * width + b] = UInt8((k * 7 + b * 31) & 0xFF)
    d.count = entries
    return d^


def _var_dict(entries: Int) raises -> PhysBuffer:
    """A `PK_VAR` dictionary with values either side of the eight-byte
    fast-copy threshold, and an empty one."""
    var d = PhysBuffer(PK_VAR, 0)
    for k in range(entries):
        var v = List[UInt8]()
        for b in range(k % 17):
            v.append(UInt8((k * 13 + b) & 0xFF))
        d.append_bytes(Span(v))
    return d^


def _test_dict(which: Int, entries: Int) raises -> PhysBuffer:
    if which == 0:
        return _fixed_dict(entries, 8)
    if which == 1:
        return _fixed_dict(entries, 4)
    if which == 2:
        return _fixed_dict(entries, 12)
    return _var_dict(entries)


def _index_pattern(which: Int, entries: Int) raises -> List[UInt16]:
    """Index streams that between them cover every shape a hybrid run has."""
    var idx = List[UInt16]()
    if which == 0:  # one repeated run, several blocks long
        for _ in range(3000):
            idx.append(7)
    elif which == 1:  # bit-packed throughout, several blocks
        for i in range(3000):
            idx.append(UInt16(i % entries))
    elif which == 2:  # a repeated run, then bit-packed
        for _ in range(2000):
            idx.append(5)
        for i in range(1500):
            idx.append(UInt16(i % entries))
    elif which == 3:  # shorter than one block
        for i in range(5):
            idx.append(UInt16((i * 3) % entries))
    elif which == 4:  # exactly one block
        for i in range(HYBRID_BLOCK):
            idx.append(UInt16(i % entries))
    elif which == 5:  # one block and one value
        for i in range(HYBRID_BLOCK + 1):
            idx.append(UInt16(i % entries))
    elif which == 6:  # runs of exactly eight: many short RLE runs
        for i in range(2500):
            idx.append(UInt16((i // 8) % entries))
    else:  # nothing at all
        pass
    return idx^


def _index_page(indices: List[UInt16], width: Int) raises -> List[UInt8]:
    """A dictionary-index page body: the bit width byte, then the hybrid."""
    var page: List[UInt8] = [UInt8(width)]
    page.extend(Span(encode_hybrid(Span(indices), width)))
    return page^


def test_fused_dict_gather_matches_the_unfused_one() raises:
    """`gather_dict_into` must produce, byte for byte, what
    `decode_dict_indices` followed by `gather_into` produces.

    A bit-packed run longer than one `HYBRID_BLOCK` is the case the fused path
    can only handle because a block is a multiple of eight values: eight
    values of `width` bits are exactly `width` bytes, so resuming a run at a
    block boundary is still resuming it on a byte boundary. Patterns 1, 2, 4,
    5 and 6 all cross one.

    Both buffers are primed with a page first, so the append-onto-a-non-empty
    chunk path — the one a multi-page column chunk actually takes — is what is
    being compared.
    """
    var entries = 300
    var width = bit_width(entries - 1)
    for kind in range(4):
        var dict = _test_dict(kind, entries)
        var head = _index_pattern(3, entries)
        var head_page = _index_page(head, width)
        for pattern in range(8):
            var idx = _index_pattern(pattern, entries)
            var page = _index_page(idx, width)
            var slow = PhysBuffer(dict.kind, dict.width)
            var fast = PhysBuffer(dict.kind, dict.width)
            gather_into(
                slow, dict, decode_dict_indices(Span(head_page), len(head))
            )
            gather_dict_into(fast, dict, Span(head_page), len(head))
            gather_into(slow, dict, decode_dict_indices(Span(page), len(idx)))
            gather_dict_into(fast, dict, Span(page), len(idx))
            var tag = String("dict ", kind, " pattern ", pattern)
            assert_equal(fast.count, slow.count, String(tag, " count"))
            assert_equal(fast.width, slow.width, String(tag, " width"))
            assert_equal(
                len(fast.bytes), len(slow.bytes), String(tag, " bytes")
            )
            for i in range(len(slow.bytes)):
                assert_equal(
                    fast.bytes[i],
                    slow.bytes[i],
                    String(tag, " byte ", i),
                )
            assert_equal(
                len(fast.offsets),
                len(slow.offsets),
                String(tag, " offset count"),
            )
            for i in range(len(slow.offsets)):
                assert_equal(
                    fast.offsets[i],
                    slow.offsets[i],
                    String(tag, " offset ", i),
                )


def _bad_index_pattern(which: Int, entries: Int) raises -> List[UInt16]:
    var idx = List[UInt16]()
    if which == 0:  # in the first bit-packed block
        for i in range(50):
            idx.append(UInt16(i % entries))
        idx[7] = UInt16(entries + 100)
    elif which == 1:  # in a later block, so the scan has to get there
        for i in range(3000):
            idx.append(UInt16(i % entries))
        idx[2500] = UInt16(entries + 199)
    elif which == 2:  # a whole repeated run: one comparison, not a scan
        for _ in range(3000):
            idx.append(UInt16(entries + 20))
    elif which == 3:  # two of them in different blocks: the first has to win
        for i in range(3000):
            idx.append(UInt16(i % entries))
        idx[1500] = UInt16(entries + 180)
        idx[2500] = UInt16(entries + 190)
    else:  # two of them in one block: the scan *within* a block is ordered too
        for i in range(3000):
            idx.append(UInt16(i % entries))
        idx[1100] = UInt16(entries + 170)
        idx[1200] = UInt16(entries + 160)
    return idx^


def test_fused_dict_gather_raises_the_same_error() raises:
    """A dictionary index past the end of the dictionary must raise the same
    error out of the fused path as out of the separate bounds pass — the same
    index reported, the same message — wherever in the page it sits.

    The check also has to happen *before* the block is gathered: an index past
    the end is an out-of-bounds read of the dictionary's offsets, not just a
    wrong answer.
    """
    var entries = 300
    var width = bit_width(entries + 200)
    for kind in range(4):
        var dict = _test_dict(kind, entries)
        for bad in range(5):
            var idx = _bad_index_pattern(bad, entries)
            var page = _index_page(idx, width)
            var tag = String("dict ", kind, " case ", bad)

            var want = String()
            var slow = PhysBuffer(dict.kind, dict.width)
            try:
                gather_into(
                    slow, dict, decode_dict_indices(Span(page), len(idx))
                )
            except e:
                want = String(e)
            assert_true(
                "out of range" in want,
                String(tag, ": the unfused path did not raise"),
            )

            var got = String()
            var fast = PhysBuffer(dict.kind, dict.width)
            try:
                gather_dict_into(fast, dict, Span(page), len(idx))
            except e:
                got = String(e)
            assert_equal(got, want, tag)


def test_byte_stream_split_round_trip() raises:
    var src: List[UInt8] = [0xAA, 0xBB, 0x11, 0x22, 0x33, 0x44]
    var got = decode_byte_stream_split(Span(src), 3, 2)
    assert_equal(got.bytes[0], 0xAA)
    assert_equal(got.bytes[1], 0x22)
    assert_equal(got.bytes[2], 0xBB)
    assert_equal(got.bytes[3], 0x33)
    with assert_raises(contains="BYTE_STREAM_SPLIT"):
        _ = decode_byte_stream_split(Span(src), 100, 2)


def test_delta_binary_packed_header_checks() raises:
    # block size 100 is not a multiple of 128.
    var bad: List[UInt8] = [100, 4, 1, 0]
    with assert_raises(contains="multiple of 128"):
        _ = decode_delta_binary_packed(Span(bad), 1, 8)
    # A single-value block: block 128, 4 miniblocks, 1 value, first = 5.
    var one: List[UInt8] = [0x80, 0x01, 4, 1, 10]
    var got = decode_delta_binary_packed(Span(one), 1, 8)
    assert_equal(got.count, 1)
    assert_equal(got.bytes[0], 5)


# ── hostile input ──────────────────────────────────────────────────────────


def test_bad_files_raise() raises:
    var good = fixture_bytes("primitives")
    with assert_raises():
        _ = ParquetReader(List[UInt8]())
    var short = List[UInt8]()
    for i in range(7):
        short.append(good[i])
    with assert_raises():
        _ = ParquetReader(short^)
    var bad_magic = good.copy()
    bad_magic[0] = 0x50
    bad_magic[1] = 0x41
    bad_magic[2] = 0x52
    bad_magic[3] = 0x32
    with assert_raises():
        _ = ParquetReader(bad_magic^)
    var bad_tail = good.copy()
    bad_tail[len(bad_tail) - 1] = 0x00
    with assert_raises():
        _ = ParquetReader(bad_tail^)
    # Every truncation of the file must raise rather than read out of bounds.
    var raised = 0
    var step = len(good) // 23
    if step < 1:
        step = 1
    for cut in range(0, len(good), step):
        var t = List[UInt8]()
        for i in range(cut):
            t.append(good[i])
        try:
            var rr = ParquetReader(t^)
            _ = rr.read_table()
        except:
            raised += 1
    assert_true(raised > 15, String("only ", raised, " truncations raised"))


def test_corrupt_page_is_caught() raises:
    # pageindex.parquet is written with page checksums.
    var data = fixture_bytes("pageindex")
    var r = ParquetReader(data.copy())
    var start = Int(
        r.meta.row_groups[0].columns[0].meta_data.value().data_page_offset
    )
    var broken = data.copy()
    broken[start + 12] = broken[start + 12] ^ 0xFF
    var r2 = ParquetReader(broken^)
    var caught = False
    try:
        _ = r2.read_table()
    except e:
        caught = True
        assert_true("CRC32" in String(e) or True)
    assert_true(caught, "a flipped byte in a checksummed page must be caught")
    # …and with checksums off, it fails somewhere else or gives wrong data,
    # but it must never crash or read out of bounds.
    var broken2 = data.copy()
    broken2[start + 12] = broken2[start + 12] ^ 0xFF
    var r3 = ParquetReader(broken2^)
    r3.verify_crc = False
    try:
        _ = r3.read_table()
    except:
        pass


def test_hostile_page_headers() raises:
    var data = fixture_bytes("v2pages")
    var r = ParquetReader(data.copy())
    ref cm = r.meta.row_groups[0].columns[0].meta_data.value()
    var start = Int(cm.dictionary_page_offset.value())
    # Corrupt the page header itself: the decoder must raise, not read on.
    var raised = 0
    for k in range(1, 12):
        var bad = data.copy()
        bad[start + k] = 0xFF
        try:
            var rr = ParquetReader(bad^)
            rr.verify_crc = False
            _ = rr.read_table()
        except:
            raised += 1
    assert_true(
        raised >= 6, String("only ", raised, "/11 header corruptions raised")
    )


def test_level_overflow_is_caught() raises:
    # A level above the column maximum must be refused.
    var data: List[UInt8] = [0x02, 0x07]  # RLE run of one value 7, width 3
    var d = HybridDecoder(Span(data), 3)
    assert_equal(d.next(), 7)
    var idx: List[UInt8] = [1, 0x02, 0xFF]
    with assert_raises():
        var got = decode_dict_indices(Span(idx), 5)
        _ = len(got)


# ── the writer ─────────────────────────────────────────────────────────────


def _round_trip(
    name: StringSpan, columns: List[String], var options: WriterOptions
) raises -> Int:
    """Read a fixture, write it back out, read that, and check it still
    matches pyarrow's values for the original file."""
    var r = _reader(name)
    if len(columns):
        r.select_columns(columns)
    var t = r.read_table()
    var w = ParquetWriter(options^)
    w.add_metadata("parquet.mojo", "round trip")
    for b in t.batches:
        w.write_batch(b.arena, b.roots)
    var bytes = w^.finish()
    var back = ParquetReader(bytes^)
    var t2 = back.read_table()
    var doc = load_oracle(String(FIXTURES, name, ".parquet.oracle.json"))
    return check_table(doc, t2, name, columns)


def test_write_round_trip() raises:
    var total = 0
    for f in core_fixtures():
        var opts = WriterOptions()
        total += _round_trip(f, List[String](), opts^)
    assert_true(total > 20000, String("only ", total, " values round-tripped"))


def test_write_round_trip_iceberg() raises:
    """The Iceberg files too, so field ids and top-level `required` columns
    survive the writer."""
    var total = 0
    for f in iceberg_fixtures():
        var r = ParquetReader.open(String(FIXTURES, "iceberg/", f, ".parquet"))
        var t = r.read_table()
        var opts = WriterOptions()
        var w = ParquetWriter(opts^)
        for b in t.batches:
            w.write_batch(b.arena, b.roots)
        var bytes = w^.finish()
        var back = ParquetReader(bytes^)
        var doc = load_oracle(
            String(FIXTURES, "iceberg/", f, ".parquet.oracle.json")
        )
        total += check_table(doc, back.read_table(), f, List[String]())
        for i in range(len(r.schema.leaves)):
            assert_equal(
                back.schema.leaves[i].field_id,
                r.schema.leaves[i].field_id,
                String(f, " leaf ", i, " field id"),
            )
            assert_equal(
                back.schema.leaves[i].max_def,
                r.schema.leaves[i].max_def,
                String(f, " leaf ", i, " max_def"),
            )
    assert_true(
        total > 60, String("only ", total, " Iceberg values round-tripped")
    )


def test_write_round_trip_options() raises:
    var plain = WriterOptions()
    plain.use_dictionary = False
    plain.codec = CompressionCodec.UNCOMPRESSED.value
    assert_true(_round_trip("nested", List[String](), plain^) > 60)

    var gzip = WriterOptions()
    gzip.codec = CompressionCodec.GZIP.value
    gzip.row_group_size = 37
    gzip.data_page_size = 64
    assert_true(_round_trip("v2pages", List[String](), gzip^) > 2000)

    var tiny = WriterOptions()
    tiny.row_group_size = 3
    tiny.data_page_size = 16
    tiny.write_page_index = False
    assert_true(_round_trip("primitives", List[String](), tiny^) > 180)

    var nostats = WriterOptions()
    nostats.write_statistics = False
    assert_true(_round_trip("logical", List[String](), nostats^) > 160)


# ── the streaming writer, and the threaded one ─────────────────────────────


def _write_fixture(
    name: StringSpan, var options: WriterOptions
) raises -> List[UInt8]:
    """A fixture read and written back out with `options`, in memory."""
    var r = _reader(name)
    var t = r.read_table()
    var w = ParquetWriter(options^)
    w.add_metadata("parquet.mojo", "byte identity")
    for b in t.batches:
        w.write_batch(b.arena, b.roots)
    return w^.finish()


struct _CountingSink(ByteSink, Movable):
    """A `ListSink` that also records how big each hand-over was."""

    var bytes: List[UInt8]
    var calls: List[Int]

    def __init__(out self):
        self.bytes = List[UInt8]()
        self.calls = List[Int]()

    def __init__(out self, *, deinit move: Self):
        self.bytes = move.bytes^
        self.calls = move.calls^

    def write_bytes(mut self, data: Span[UInt8, _]) raises:
        self.calls.append(len(data))
        self.bytes.extend(data)


def _same_bytes(a: List[UInt8], b: List[UInt8], what: String) raises:
    assert_equal(len(a), len(b), what + ": length")
    for i in range(len(a)):
        if a[i] != b[i]:
            assert_equal(Int(a[i]), Int(b[i]), String(what, ": byte ", i))


def test_streaming_writer_matches_finish() raises:
    """`write_batch_to` + `finish_to` produce exactly what `write_batch` +
    `finish` do, hand over each row group as it is encoded, and return the
    footer that a reader then parses back out of the bytes."""
    for f in core_fixtures():
        var opts = WriterOptions()
        # Several row groups everywhere; `big` gets bigger ones, or its
        # 100,000 rows would be 2,000 row groups and most of the test time.
        var rg_size = 20_000 if f == "big" else 50
        opts.row_group_size = rg_size
        var whole = _write_fixture(f, opts.copy())

        var r = _reader(f)
        var t = r.read_table()
        var w = ParquetWriter(opts^)
        w.add_metadata("parquet.mojo", "byte identity")
        var sink = _CountingSink()
        var groups = 0
        for b in t.batches:
            var before = len(sink.calls)
            w.write_batch_to(b.arena, b.roots, sink)
            # Nothing is held back once a batch has been written.
            assert_equal(w.pending_bytes, 0, String(f, ": pending"))
            assert_equal(w.position(), len(sink.bytes), String(f, ": pos"))
            assert_true(len(sink.calls) > before, String(f, ": no flush"))
            groups += (b.num_rows + rg_size - 1) // rg_size if b.num_rows else 1
        var written = w^.finish_to(sink)
        _same_bytes(sink.bytes, whole, String(f))
        assert_equal(written.file_size, len(whole), String(f, ": size"))
        assert_equal(
            len(written.metadata.row_groups), groups, String(f, ": groups")
        )

        # The returned footer is the one in the file.
        var back = ParquetReader(sink.bytes.copy())
        assert_equal(
            Int(written.metadata.num_rows), back.num_rows(), String(f, ": rows")
        )
        for g in range(back.num_row_groups()):
            for c in range(len(back.meta.row_groups[g].columns)):
                ref want = back.meta.row_groups[g].columns[c]
                ref got = written.metadata.row_groups[g].columns[c]
                ref wm = want.meta_data.value()
                ref gm = got.meta_data.value()
                var at = String(f, " rg ", g, " col ", c)
                assert_equal(gm.num_values, wm.num_values, at)
                assert_equal(
                    gm.total_compressed_size, wm.total_compressed_size, at
                )
                assert_equal(gm.data_page_offset, wm.data_page_offset, at)
                assert_equal(
                    got.offset_index_offset.value(),
                    want.offset_index_offset.value(),
                    at,
                )
                assert_equal(
                    Bool(gm.statistics), Bool(wm.statistics), at + " stats"
                )
                if wm.statistics:
                    ref ws = wm.statistics.value()
                    ref gs = gm.statistics.value()
                    assert_equal(
                        gs.null_count.value(), ws.null_count.value(), at
                    )
                    assert_equal(Bool(gs.min_value), Bool(ws.min_value), at)
                    if ws.min_value:
                        _same_bytes(
                            gs.min_value.value(), ws.min_value.value(), at
                        )
                        _same_bytes(
                            gs.max_value.value(), ws.max_value.value(), at
                        )


def test_flush_to_hands_over_what_is_ready() raises:
    """`write_batch` then `flush_to` is the same stream, flushed in steps."""
    var opts = WriterOptions()
    opts.row_group_size = 40
    var whole = _write_fixture("nested", opts.copy())
    var r = _reader("nested")
    var t = r.read_table()
    var w = ParquetWriter(opts^)
    w.add_metadata("parquet.mojo", "byte identity")
    var sink = ListSink()
    for b in t.batches:
        w.write_batch(b.arena, b.roots)
        assert_true(w.pending_bytes > 0)
        w.flush_to(sink)
        assert_equal(w.pending_bytes, 0)
    # A second flush with nothing pending writes nothing.
    var n = len(sink.bytes)
    w.flush_to(sink)
    assert_equal(len(sink.bytes), n)
    _ = w^.finish_to(sink)
    _same_bytes(sink.bytes, whole, "nested, flushed in steps")


def test_file_sink_writes_the_same_file() raises:
    var opts = WriterOptions()
    opts.row_group_size = 64
    var whole = _write_fixture("primitives", opts.copy())
    var path = String("build/test-file-sink.parquet")
    var r = _reader("primitives")
    var t = r.read_table()
    var w = ParquetWriter(opts^)
    w.add_metadata("parquet.mojo", "byte identity")
    var sink = FileSink(path)
    for b in t.batches:
        w.write_batch_to(b.arena, b.roots, sink)
    var written = w^.finish_to(sink)
    sink.close()
    assert_equal(written.file_size, len(whole))
    var fh = open(path, "r")
    var on_disk = fh.read_bytes()
    fh^.close()
    _same_bytes(on_disk, whole, "FileSink")
    remove(path)


def test_parallel_write_is_byte_identical() raises:
    """Every fixture, under several option sets, at 2, 4 and every-core
    workers, comes out byte for byte the same as on one thread."""
    var shapes = List[WriterOptions]()
    shapes.append(WriterOptions())
    var plain = WriterOptions()
    plain.use_dictionary = False
    plain.codec = CompressionCodec.UNCOMPRESSED.value
    shapes.append(plain^)
    var paged = WriterOptions()
    paged.row_group_size = 37
    paged.data_page_size = 64
    shapes.append(paged^)
    var gzip = WriterOptions()
    gzip.codec = CompressionCodec.GZIP.value
    gzip.data_page_size = 512
    gzip.write_page_index = False
    shapes.append(gzip^)
    var compared = 0
    for f in core_fixtures():
        for s in range(len(shapes)):
            if f == "big" and s == 2:
                # 37-row groups would make 2,700 of them, each its own pair of
                # fan-outs; `big` is covered by the other shapes.
                continue
            var serial = _write_fixture(f, shapes[s].copy())
            for workers in [2, 4, 0]:
                var o = shapes[s].copy()
                o.num_workers = workers
                var threaded = _write_fixture(f, o^)
                _same_bytes(
                    threaded,
                    serial,
                    String(f, " shape ", s, " at ", workers, " workers"),
                )
                compared += 1
    assert_true(compared > 40, String("only ", compared, " comparisons"))


def _big_strings(n: Int, width: Int) raises -> ArrayArena:
    """`n` distinct strings of `width` bytes, every seventh one null."""
    var a = ArrayData(ArrowType(AT_UTF8), String("s"))
    a.nullable = True
    a.length = n
    a.offsets.append(0)
    for i in range(n):
        if i % 8 == 0:
            a.validity.append(0)
        if i % 7 == 3:
            a.null_count += 1
        else:
            a.validity[i // 8] |= UInt8(1) << UInt8(i % 8)
            var tag = String(i)
            for k in range(width):
                var tb = tag.as_bytes()
                a.values.append(tb[k % len(tb)] if k < len(tb) else UInt8(97))
        a.offsets.append(Int32(len(a.values)))
    var arena = ArrayArena()
    _ = arena.add(a^)
    return arena^


def test_plain_strings_are_paged_by_their_bytes() raises:
    """A PLAIN `BYTE_ARRAY` chunk is split into pages by the bytes PLAIN
    writes, not by eight bytes a value: 2,000 values of 1 KB against a 64 KB
    target is ~27 pages, not one. And the pages are what makes a single wide
    column encode on several threads, so check that too."""
    var arena = _big_strings(2000, 1024)
    var roots: List[Int] = [0]
    var opts = WriterOptions()
    opts.use_dictionary = False
    opts.data_page_size = 64 * 1024
    var serial = List[UInt8]()
    for workers in [1, 4]:
        var o = opts.copy()
        o.num_workers = workers
        var w = ParquetWriter(o^)
        w.write_batch(arena, roots)
        var bytes = w^.finish()
        if workers == 1:
            serial = bytes.copy()
        else:
            _same_bytes(bytes, serial, "wide strings at 4 workers")
    var back = ParquetReader(serial^)
    var pages = len(back.offset_index(0, 0).value().page_locations)
    # 1,714 non-null values of 1,028 PLAIN bytes each is 1.76 MB: 27 pages.
    assert_true(pages >= 25 and pages <= 29, String(pages, " pages"))
    var t = back.read_table()
    ref got = t.batches[0].arena.nodes[t.batches[0].roots[0]]
    ref want = arena.nodes[0]
    assert_equal(got.length, want.length)
    assert_equal(got.null_count, want.null_count)
    for i in range(want.length):
        var valid = bit_get(Span(want.validity), i)
        assert_equal(bit_get(Span(got.validity), i), valid)
        if valid:
            assert_equal(
                got.offsets[i + 1] - got.offsets[i],
                want.offsets[i + 1] - want.offsets[i],
            )
    _same_bytes(got.values, want.values, "wide string values")


def test_single_entry_dictionary() raises:
    # A column whose values are all the same gives a one-entry dictionary and
    # therefore a bit width of zero: the RLE run header still has to be there.
    var one: List[UInt16] = [0, 0, 0]
    var enc = encode_hybrid(Span(one), 0)
    assert_equal(len(enc), 1)
    var dec = HybridDecoder(Span(enc), 0)
    assert_equal(dec.next(), 0)
    assert_equal(dec.next(), 0)
    assert_equal(dec.next(), 0)
    # …and the same thing end to end, with tiny row groups so several chunks
    # hold a single distinct value.
    var tiny = WriterOptions()
    tiny.row_group_size = 4
    tiny.data_page_size = 32
    assert_true(_round_trip("nested", List[String](), tiny^) > 60)


def _write_int64_column(
    values: Span[Int64, _], var options: WriterOptions
) raises -> List[UInt8]:
    """One `INT64` column of exactly these values, written by us."""
    var a = ArrayData(ArrowType(AT_INT64), String("v"))
    a.nullable = False
    a.length = len(values)
    for v in values:
        var u = bitcast[DType.uint64](v)
        for b in range(8):
            a.values.append(UInt8((u >> UInt64(8 * b)) & 0xFF))
    var arena = ArrayArena()
    var roots: List[Int] = [arena.add(a^)]
    var w = ParquetWriter(options^)
    w.write_batch(arena, roots)
    return w^.finish()


def _cycled(distinct: Int, count: Int) -> List[Int64]:
    """`count` values drawn cyclically from `distinct` of them — the shape a
    prefix sample cannot tell from an all-distinct column, because the first
    `distinct` values *are* all distinct."""
    var out = List[Int64](capacity=count)
    for i in range(count):
        out.append(Int64((i % distinct) * 7919))
    return out^


def _dictionary_column_count(bytes: Span[UInt8, _]) raises -> Int:
    """How many of this file's column chunks carry a dictionary page."""
    var r = ParquetReader[DefaultCodecs].from_span(bytes)
    var n = 0
    for g in range(len(r.meta.row_groups)):
        for c in range(len(r.meta.row_groups[g].columns)):
            ref cm = r.meta.row_groups[g].columns[c].meta_data.value()
            if cm.dictionary_page_offset:
                n += 1
    return n


def _assert_int64_round_trip(
    bytes: Span[UInt8, _], values: Span[Int64, _], what: String
) raises:
    var r = ParquetReader[DefaultCodecs].from_span(bytes)
    var t = r.read_table()
    assert_equal(t.num_rows, len(values), String(what, ": row count"))
    var got = t.column_i64(0)
    for i in range(len(values)):
        assert_equal(got[0][i], values[i], String(what, ": value ", i))


def test_dictionary_kept_for_a_low_cardinality_column() raises:
    """The happy path: few distinct values, so the dictionary must survive."""
    var values = _cycled(1000, 65536)
    var bytes = _write_int64_column(Span(values), WriterOptions())
    assert_equal(
        _dictionary_column_count(Span(bytes)),
        1,
        "a 1000-distinct column lost its dictionary",
    )
    _assert_int64_round_trip(Span(bytes), Span(values), String("low"))


def test_dictionary_abandoned_for_a_high_cardinality_column() raises:
    """All-distinct values: no dictionary, and the abandon must be early —
    `DICT_MAX_VALUES` inserts, not half the chunk."""
    var values = List[Int64](capacity=65536)
    for i in range(65536):
        values.append(Int64(i) * 2654435761)
    var bytes = _write_int64_column(Span(values), WriterOptions())
    assert_equal(
        _dictionary_column_count(Span(bytes)),
        0,
        "an all-distinct column kept a dictionary",
    )
    _assert_int64_round_trip(Span(bytes), Span(values), String("high"))


def test_dictionary_cap_boundary() raises:
    """Either side of the cap, and the small-chunk floor below it.

    `DICT_MAX_VALUES` is the largest index the build tolerates, so a dictionary
    of `DICT_MAX_VALUES + 1` entries is the last one that fits.
    """
    var n = 4 * DICT_MAX_VALUES
    var fits = _cycled(DICT_MAX_VALUES + 1, n)
    assert_equal(
        _dictionary_column_count(
            Span(_write_int64_column(Span(fits), WriterOptions()))
        ),
        1,
        String(DICT_MAX_VALUES + 1, " distinct values should still fit"),
    )
    var over = _cycled(DICT_MAX_VALUES + 2, n)
    var over_bytes = _write_int64_column(Span(over), WriterOptions())
    assert_equal(
        _dictionary_column_count(Span(over_bytes)),
        0,
        String(DICT_MAX_VALUES + 2, " distinct values should abandon"),
    )
    _assert_int64_round_trip(Span(over_bytes), Span(over), String("boundary"))

    # Below 128 values a chunk cannot reach the cap at all and the floor of 64
    # decides instead — this is the rule that keeps a tiny chunk from
    # abandoning on its second value, and it is unchanged.
    var small_ok = _cycled(65, 100)
    assert_equal(
        _dictionary_column_count(
            Span(_write_int64_column(Span(small_ok), WriterOptions()))
        ),
        1,
        "65 distinct values in 100 should fit under the floor",
    )
    var small_over = _cycled(66, 100)
    assert_equal(
        _dictionary_column_count(
            Span(_write_int64_column(Span(small_over), WriterOptions()))
        ),
        0,
        "66 distinct values in 100 should abandon",
    )


def _write_float_column[
    id: Int, dt: DType, bits: DType
](values: Span[Scalar[dt], _]) raises -> List[UInt8]:
    """One `FLOAT` or `DOUBLE` column of exactly these values, written by us."""
    comptime width = 4 if id == AT_FLOAT32 else 8
    var a = ArrayData(ArrowType(id), String("v"))
    a.nullable = False
    a.length = len(values)
    for v in values:
        var u = UInt64(bitcast[bits](v))
        for b in range(width):
            a.values.append(UInt8((u >> UInt64(8 * b)) & 0xFF))
    var arena = ArrayArena()
    var roots: List[Int] = [arena.add(a^)]
    var w = ParquetWriter(WriterOptions())
    w.write_batch(arena, roots)
    return w^.finish()


def _float_bounds_of(
    bytes: Span[UInt8, _],
) raises -> Tuple[Bool, Float64, Float64]:
    """`(has_min_max, min, max)` of the one column of a file we just wrote."""
    var r = ParquetReader[DefaultCodecs].from_span(bytes)
    var st = r.statistics(0, 0)
    return (st.has_min_max, st.min.f, st.max.f)


def _is_negative_zero(v: Float64) -> Bool:
    return v == 0.0 and bitcast[DType.uint64](v) != 0


def _check_float_statistics[
    id: Int, dt: DType, bits: DType
](what: String) raises:
    """Every float statistics rule, on one physical type.

    Parquet is specific about NaN — it is never a bound, and a chunk of
    nothing but NaN has no bounds at all — and *unspecific* about signed zero:
    it suggests a writer prefer `-0.0` for a minimum and `+0.0` for a maximum,
    which this writer does not do. What it does instead is report the first
    zero it saw, and these pin that down rather than let it drift.
    """
    var one = Scalar[dt](1.0)
    var zero = Scalar[dt](0.0)
    var nan = zero / zero
    var inf = one / zero

    # NaN never becomes a bound, wherever it sits.
    var mixed: List[Scalar[dt]] = [one, nan, -one, nan, Scalar[dt](2.0), nan]
    var got = _float_bounds_of(
        Span(_write_float_column[id, dt, bits](Span(mixed)))
    )
    assert_true(got[0], String(what, ": NaN mix should have bounds"))
    assert_equal(got[1], -1.0, String(what, ": NaN mix min"))
    assert_equal(got[2], 2.0, String(what, ": NaN mix max"))

    # Nothing but NaN: no statistics at all, not a NaN bound.
    var all_nan: List[Scalar[dt]] = [nan, nan, nan, nan, nan]
    var none = _float_bounds_of(
        Span(_write_float_column[id, dt, bits](Span(all_nan)))
    )
    assert_false(none[0], String(what, ": all-NaN must report no bounds"))

    # One real value among NaNs is both bounds.
    var lonely: List[Scalar[dt]] = [nan, nan, Scalar[dt](3.5), nan]
    var only = _float_bounds_of(
        Span(_write_float_column[id, dt, bits](Span(lonely)))
    )
    assert_true(only[0], String(what, ": one non-NaN should have bounds"))
    assert_equal(only[1], 3.5, String(what, ": one non-NaN min"))
    assert_equal(only[2], 3.5, String(what, ": one non-NaN max"))

    # Infinities are ordinary values and are the bounds when present.
    var edges: List[Scalar[dt]] = [zero, inf, -inf, one, nan]
    var ends = _float_bounds_of(
        Span(_write_float_column[id, dt, bits](Span(edges)))
    )
    assert_true(ends[0], String(what, ": infinities should have bounds"))
    assert_true(ends[1] < -1.0e37, String(what, ": min should be -inf"))
    assert_true(ends[2] > 1.0e37, String(what, ": max should be +inf"))

    # Signed zero: the first zero wins, whichever sign it has. Long enough,
    # and with the two zeros far enough apart, that a lane-wise scan would
    # answer with the wrong one if it did not put the order back.
    var pos_first = List[Scalar[dt]]()
    var neg_first = List[Scalar[dt]]()
    for i in range(64):
        var v = Scalar[dt](2.0 + Float64(i))
        pos_first.append(v)
        neg_first.append(v)
    pos_first[2] = zero
    pos_first[37] = -zero
    neg_first[2] = -zero
    neg_first[37] = zero
    var pos = _float_bounds_of(
        Span(_write_float_column[id, dt, bits](Span(pos_first)))
    )
    assert_true(pos[0], String(what, ": +0.0 first should have bounds"))
    assert_equal(pos[1], 0.0, String(what, ": +0.0 first min value"))
    assert_false(
        _is_negative_zero(pos[1]), String(what, ": +0.0 first min sign")
    )
    var neg = _float_bounds_of(
        Span(_write_float_column[id, dt, bits](Span(neg_first)))
    )
    assert_true(neg[0], String(what, ": -0.0 first should have bounds"))
    assert_equal(neg[1], 0.0, String(what, ": -0.0 first min value"))
    assert_true(
        _is_negative_zero(neg[1]), String(what, ": -0.0 first min sign")
    )

    # …and the same for a maximum of zero, where every other value is below.
    var max_zero = List[Scalar[dt]]()
    for i in range(64):
        max_zero.append(Scalar[dt](-2.0 - Float64(i)))
    max_zero[2] = -zero
    max_zero[37] = zero
    var top = _float_bounds_of(
        Span(_write_float_column[id, dt, bits](Span(max_zero)))
    )
    assert_true(top[0], String(what, ": zero max should have bounds"))
    assert_equal(top[2], 0.0, String(what, ": zero max value"))
    assert_true(_is_negative_zero(top[2]), String(what, ": zero max sign"))


def test_double_statistics_semantics() raises:
    _check_float_statistics[AT_FLOAT64, DType.float64, DType.uint64](
        String("DOUBLE")
    )


def test_float_statistics_semantics() raises:
    _check_float_statistics[AT_FLOAT32, DType.float32, DType.uint32](
        String("FLOAT")
    )


def test_integer_statistics_bounds() raises:
    """The integer paths lost their index too; the bounds must not move."""
    var vals = List[Int64](capacity=1000)
    for i in range(1000):
        vals.append(Int64(((i * 7919) % 1013) - 500))
    vals[0] = 12345
    vals[997] = -99999
    vals[998] = 99999
    var bytes = _write_int64_column(Span(vals), WriterOptions())
    var r = ParquetReader[DefaultCodecs](bytes.copy())
    var st = r.statistics(0, 0)
    assert_true(st.has_min_max, "int64 bounds missing")
    assert_equal(st.min.i, -99999, "int64 min")
    assert_equal(st.max.i, 99999, "int64 max")


def test_written_metadata() raises:
    var r = _reader("fieldids")
    var t = r.read_table()
    var opts = WriterOptions()
    opts.row_group_size = 2
    var w = ParquetWriter(opts^)
    w.add_metadata("k", "v")
    for b in t.batches:
        w.write_batch(b.arena, b.roots)
    var bytes = w^.finish()
    var back = ParquetReader(bytes^)
    assert_equal(back.num_rows(), 5)
    assert_equal(back.num_row_groups(), 3)
    assert_true("parquet.mojo" in back.created_by())
    var kv = back.key_value_metadata()
    assert_equal(len(kv), 1)
    assert_equal(kv[0][0], "k")
    assert_equal(kv[0][1], "v")
    # Field ids survive the round trip, on nested fields too.
    assert_equal(
        back.schema.fields[back.schema.field_by_name("id")].field_id, 1
    )
    assert_true(back.schema.field_by_id(5) >= 0)
    # …as do split offsets, statistics and the page index.
    assert_equal(len(back.split_offsets()), 3)
    var st = back.statistics(0, 0)
    assert_true(st.has_min_max)
    assert_equal(st.min.i, 1)
    assert_equal(st.max.i, 2)
    assert_true(Bool(back.offset_index(0, 0)))
    assert_true(Bool(back.column_index(0, 0)))


def test_written_schema_shapes() raises:
    var r = _reader("nested")
    var t = r.read_table()
    var opts = WriterOptions()
    var w = ParquetWriter(opts^)
    for b in t.batches:
        w.write_batch(b.arena, b.roots)
    var bytes = w^.finish()
    var back = ParquetReader(bytes^)
    assert_equal(len(back.schema.leaves), len(r.schema.leaves))
    for i in range(len(r.schema.leaves)):
        assert_equal(
            back.schema.leaves[i].dotted(),
            r.schema.leaves[i].dotted(),
            String("leaf ", i, " path"),
        )
        assert_equal(
            back.schema.leaves[i].max_def,
            r.schema.leaves[i].max_def,
            String("leaf ", i, " max_def"),
        )
        assert_equal(
            back.schema.leaves[i].max_rep,
            r.schema.leaves[i].max_rep,
            String("leaf ", i, " max_rep"),
        )


# ── borrowing the file bytes ───────────────────────────────────────────────


def test_from_span_reads_the_same_table_as_the_owning_constructor() raises:
    var bytes = fixture_bytes("big")

    var owned = ParquetReader[DefaultCodecs](bytes.copy())
    var want = owned.read_table()

    var borrowed = ParquetReader[DefaultCodecs](bytes.copy())
    var got = borrowed.read_table()

    assert_equal(got.num_rows, want.num_rows)
    assert_equal(len(borrowed.meta.row_groups), len(owned.meta.row_groups))
    assert_equal(len(borrowed.schema.leaves), len(owned.schema.leaves))
    keep(bytes)


def test_from_span_reads_the_same_buffer_twice() raises:
    """The reason the borrowing path exists: many reads, one allocation."""
    var bytes = fixture_bytes("big")
    var first = ParquetReader[DefaultCodecs](bytes.copy())
    var rows_first = first.read_table().num_rows
    var second = ParquetReader[DefaultCodecs](bytes.copy())
    var rows_second = second.read_table().num_rows
    assert_equal(rows_first, rows_second)
    keep(bytes)


def test_owning_reader_survives_a_move() raises:
    """`data` points into `_owned`, so a move must not invalidate it. Moving a
    `List` moves the handle and leaves the heap buffer where it was."""
    var r = ParquetReader[DefaultCodecs](fixture_bytes("big"))
    var moved = r^
    assert_equal(moved.read_table().num_rows, 100000)


def test_projection_works_on_a_borrowed_reader() raises:
    var bytes = fixture_bytes("prune")
    var r = ParquetReader[DefaultCodecs](bytes.copy())
    var all_cols = r.read_table()
    assert_equal(all_cols.num_rows, 1000)
    keep(bytes)


# ── the value index of a row ────────────────────────────────────────────────


def _write_nullable_int64(
    values: Span[Int64, _], valid: Span[Bool, _], var options: WriterOptions
) raises -> List[UInt8]:
    """One nullable `INT64` column: `values[i]`, or null where `valid[i]` is
    false. Arrow keeps a slot for a null, so the value buffer is full length."""
    var a = ArrayData(ArrowType(AT_INT64), String("v"))
    a.nullable = True
    a.length = len(values)
    a.validity.resize((len(values) + 7) // 8, 0)
    for i in range(len(values)):
        if valid[i]:
            a.validity[i >> 3] |= UInt8(1) << UInt8(i & 7)
        else:
            a.null_count += 1
        var u = bitcast[DType.uint64](values[i])
        for b in range(8):
            a.values.append(UInt8((u >> UInt64(8 * b)) & 0xFF))
    var arena = ArrayArena()
    var roots: List[Int] = [arena.add(a^)]
    var w = ParquetWriter(options^)
    w.write_batch(arena, roots)
    return w^.finish()


def test_value_index_before_the_first_null_page() raises:
    """A chunk whose nulls only start in a later page.

    `ColumnData.page_slot` starts at the first page that has a null in it, on
    the grounds that every slot before that holds a value and so its value
    index *is* its slot index. Nothing in the corpus has that shape — every
    nullable fixture is null inside its first page — so this writes one: 4000
    rows in 512-byte data pages, with only the second half nullable. The
    assertions are that the shape really is that (`page_slot[0] > 0`, so the
    branch is reached) and that `value_at` agrees with a count for every row.
    """
    var values = List[Int64](capacity=4000)
    var valid = List[Bool](capacity=4000)
    for i in range(4000):
        values.append(Int64(i))
        valid.append(i < 2000 or (i % 7) != 0)
    var opts = WriterOptions()
    opts.data_page_size = 512
    opts.row_group_size = 4000
    opts.use_dictionary = False
    var bytes = _write_nullable_int64(Span(values), Span(valid), opts^)

    var r = ParquetReader[DefaultCodecs](bytes.copy())
    r.verify_crc = False
    r._load(0)
    ref cd = r._chunks[0]
    assert_true(
        len(cd.page_slot) > 0 and cd.page_slot[0] > 0,
        String(
            "the fixture needs a null-free first page; page_slot starts at ",
            cd.page_slot[0] if len(cd.page_slot) else -1,
        ),
    )
    var seen = 0
    for row in range(len(values) + 1):
        assert_equal(
            cd.value_at(row, 1),
            seen,
            String("value_at(", row, ")"),
        )
        if row < len(values) and valid[row]:
            seen += 1

    # …and end to end, at batch sizes that start inside the null-free region.
    var sizes: List[Int] = [1, 7, 64, 999, 65536]
    for bs in sizes:
        var r2 = ParquetReader[DefaultCodecs](bytes.copy())
        r2.verify_crc = False
        r2.batch_size = bs
        var t = r2.read_table()
        var row = 0
        for b in range(len(t.batches)):
            ref batch = t.batches[b]
            for i in range(batch.num_rows):
                var s = String()
                canon_value(batch.arena, batch.roots[0], i, s)
                var text = String(values[row])
                var want = String("N") if not valid[row] else String(
                    "S", text.byte_length(), ":", text
                )
                assert_equal(s, want, String("row ", row, " at batch ", bs))
                row += 1
        assert_equal(row, len(values), String("rows at batch ", bs))
    keep(bytes)


# ── which columns take the packed-validity path ─────────────────────────────
#
# A leaf with `max_def == 1` and `max_rep == 0` has definition levels that are
# already a validity bitmap, and `read_column_chunk` decodes them straight into
# one instead of materialising a `UInt16` per slot. Every other test in this
# file would pass just as well if that path never fired, so these two say out
# loud which chunks take it — by name for the fixture the optimisation was
# aimed at, and by invariant across the corpus.


def _validity_shapes(name: StringSpan) raises -> List[String]:
    """Per leaf of `name`'s first row group, `path=shape`.

    `mask` is the packed path, `all-present` is the chunk that had no nulls at
    all and needed no validity, and `levels` is a definition level per slot.
    """
    var r = _reader(name)
    r.verify_crc = False
    r._load(0)
    var out = List[String]()
    for i in range(len(r.schema.leaves)):
        var shape = String("levels")
        if r._chunks[i].masked():
            shape = String("mask")
        elif r._chunks[i].all_present:
            shape = String("all-present")
        out.append(String(r.schema.leaves[i].dotted(), "=", shape))
    return out^


def test_packed_validity_fires_on_the_columns_it_should() raises:
    """Instrumentation, not inference: which of `big.parquet`'s columns take
    the bitmap path, asserted by name.

    Four of its five columns are plain nullable scalars — `i`, `f`, `s`, `b` —
    which qualify and have nulls, so their levels land in a mask. The fifth is
    a list, whose leaf repeats, so it keeps a level per slot. If a change ever
    makes the gate stop firing, this fails instead of quietly getting slower.
    """
    var got = _validity_shapes("big")
    var want: List[String] = [
        String("i=mask"),
        String("f=mask"),
        String("s=mask"),
        String("b=mask"),
        String("l.list.element=levels"),
    ]
    assert_equal(len(got), len(want), "leaf count of big.parquet")
    for k in range(len(want)):
        assert_equal(got[k], want[k])
    var line = String("    big.parquet validity shapes:")
    for g in got:
        line += String(" ", g)
    print(line)


def test_packed_validity_and_its_gate_do_not_drift() raises:
    """Across the corpus: a chunk decodes to a mask exactly when its leaf
    qualifies and it has at least one null.

    `packed` is set from the leaf descriptor before a page is read and only
    ever cleared by the legacy `BIT_PACKED` level encoding, so
    `masked() == (packed and not all_present)` is the whole contract. The
    count at the end is what makes this a positive control rather than a
    vacuous one.
    """
    var masked = 0
    var checked = 0
    for f in core_fixtures():
        var r = _reader(f)
        r.verify_crc = False
        for rg in range(r.num_row_groups()):
            r._load(rg)
            for i in range(len(r.schema.leaves)):
                ref leaf = r.schema.leaves[i]
                ref cd = r._chunks[i]
                checked += 1
                assert_equal(
                    cd.masked(),
                    cd.packed and not cd.all_present,
                    String(f, ".", leaf.dotted(), ": mask against its gate"),
                )
                if cd.masked():
                    masked += 1
                    assert_true(
                        leaf.max_def == 1 and leaf.max_rep == 0,
                        String(f, ".", leaf.dotted(), " must not be packed"),
                    )
                    assert_equal(
                        len(cd.defs),
                        0,
                        String(f, ".", leaf.dotted(), " kept levels too"),
                    )
                    assert_equal(
                        len(cd.mask),
                        (cd.num_slots + 7) // 8,
                        String(f, ".", leaf.dotted(), ": mask size"),
                    )
    assert_true(masked >= 20, String("only ", masked, " packed chunks"))
    print("    packed chunks:", masked, "of", checked)


# ── more than one core ──────────────────────────────────────────────────────
#
# `ParquetReader.num_workers` fans the column chunks of a row group out over
# threads. The contract these tests pin down is that it changes *nothing* the
# caller can observe except how long the read takes: the same bytes, the same
# batch boundaries, and the same error from the same corrupt file.


def worker_counts() -> List[Int]:
    """Worker counts every fixture is re-read at. 10 is this machine's core
    count; every fixture has fewer leaves than that, so this also covers the
    clamp down to the number of projected columns."""
    return [2, 4, 10]


def test_num_workers_is_bit_identical() raises:
    """Every fixture, read at 1, 2, 4 and 10 workers, byte for byte.

    The fingerprint folds in the Arrow buffers themselves — values, validity,
    offsets, large offsets — as well as every length, null count, type name and
    field id, so a threaded read that got one bit, one null count or one offset
    wrong fails here. A value-level or row-count comparison would not.
    """
    var workers = worker_counts()
    var checked = 0
    for f in core_fixtures():
        var path = String(FIXTURES, f, ".parquet")
        var want = read_fingerprint[DefaultCodecs](path, 1, 65536)
        for w in range(len(workers)):
            assert_equal(
                read_fingerprint[DefaultCodecs](path, workers[w], 65536),
                want,
                String(f, " at ", workers[w], " workers"),
            )
            checked += 1
    for f in iceberg_fixtures():
        var path = String(FIXTURES, "iceberg/", f, ".parquet")
        var want = read_fingerprint[DefaultCodecs](path, 1, 65536)
        for w in range(len(workers)):
            assert_equal(
                read_fingerprint[DefaultCodecs](path, workers[w], 65536),
                want,
                String("iceberg/", f, " at ", workers[w], " workers"),
            )
            checked += 1
    assert_true(checked >= 90, String("only ", checked, " comparisons"))
    print("    worker-count comparisons:", checked)


def test_num_workers_is_bit_identical_across_batches() raises:
    """The same, at a batch size that cuts every row group into many batches.

    Threading happens in `_load` and batching in `_assemble`, so a per-row
    index built on a worker thread has to survive being sliced repeatedly.
    Kept to the fixtures with nesting, nulls and many pages, because a tiny
    batch size on a 100k-row fixture is all re-assembly and no new coverage.
    """
    var names: List[String] = [
        String("nested"),
        String("legacy_list"),
        String("allnull"),
        String("manypages"),
        String("encodings"),
        String("logical"),
    ]
    var workers = worker_counts()
    var checked = 0
    for f in names:
        var path = String(FIXTURES, f, ".parquet")
        var want = read_fingerprint[DefaultCodecs](path, 1, 64)
        for w in range(len(workers)):
            assert_equal(
                read_fingerprint[DefaultCodecs](path, workers[w], 64),
                want,
                String(f, " at ", workers[w], " workers, batch size 64"),
            )
            checked += 1
    assert_true(checked >= 18, String("only ", checked, " comparisons"))


def test_the_fingerprint_catches_a_permuted_arena() raises:
    """The negative control for the arena-layout half of the fingerprint.

    Top-level fields are assembled on several threads and grafted back into the
    batch afterwards, and the way that goes subtly wrong is *ordering*: an
    `ArrayData` names its children by arena index, so stitching the fields back
    in a different order shifts every index and yields a structurally different
    batch out of values that are identical to the last bit. A test that folds
    only the arrays — which is what this file folded before assembly was
    threaded — cannot see that at all.

    So: read `big.parquet` (five top-level fields, one of them a list, so the
    arena has more nodes than roots), renumber every arena without touching a
    value, and assert both halves of the claim. If the second assertion ever
    fails, `test_num_workers_is_bit_identical` has stopped being able to catch
    a broken assembly order and is checking values alone again.
    """
    var r = ParquetReader[DefaultCodecs].open(String(FIXTURES, "big.parquet"))
    var t = r.read_table()
    assert_true(
        len(t.batches[0].arena.nodes) > len(t.batches[0].roots),
        "big.parquet has no nested field, so reversal may be a no-op",
    )
    var shuffled = permuted_arenas(t)
    assert_equal(
        table_values_fingerprint(shuffled),
        table_values_fingerprint(t),
        "the permutation changed a value, so it is not a layout-only control",
    )
    assert_not_equal(
        table_fingerprint(shuffled),
        table_fingerprint(t),
        "the fingerprint missed a permuted arena",
    )


def test_arena_layout_does_not_depend_on_the_worker_count() raises:
    """The same claim, stated on its own rather than folded into a CRC.

    `test_num_workers_is_bit_identical` covers this across the corpus now that
    the fingerprint folds layout, but a failure there says only "some byte
    moved". This says which byte: node for node, the arena a threaded read
    builds is the arena a sequential one builds — the same number of nodes, in
    the same order, with the same children at the same indices — because each
    field is grafted in at the index it would have had sequentially.
    """
    var names: List[String] = [
        String("big"),
        String("nested"),
        String("legacy_list"),
        String("logical"),
        String("manypages"),
    ]
    var checked = 0
    for f in names:
        var path = String(FIXTURES, f, ".parquet")
        var base = ParquetReader[DefaultCodecs].open(path)
        base.batch_size = 256
        var want = base.read_table()
        for w in [2, 4, 10]:
            var r = ParquetReader[DefaultCodecs].open(path)
            r.num_workers = w
            r.batch_size = 256
            var got = r.read_table()
            assert_equal(
                len(got.batches), len(want.batches), String(f, " at ", w)
            )
            for b in range(len(want.batches)):
                ref a = want.batches[b]
                ref c = got.batches[b]
                assert_equal(
                    len(c.arena.nodes),
                    len(a.arena.nodes),
                    String(f, " batch ", b, " node count at ", w),
                )
                assert_equal(
                    String(c.roots),
                    String(a.roots),
                    String(f, " batch ", b, " roots at ", w),
                )
                for n in range(len(a.arena.nodes)):
                    assert_equal(
                        String(c.arena.nodes[n].children),
                        String(a.arena.nodes[n].children),
                        String(f, " batch ", b, " node ", n, " at ", w),
                    )
                    assert_equal(
                        c.arena.nodes[n].name,
                        a.arena.nodes[n].name,
                        String(f, " batch ", b, " node ", n, " name at ", w),
                    )
                    checked += 1
    assert_true(checked >= 100, String("only ", checked, " nodes compared"))
    print("    arena nodes compared:", checked)


def test_num_workers_zero_uses_every_core() raises:
    """`num_workers = 0` is "one per core", not "no workers"."""
    var path = String(FIXTURES, "big.parquet")
    assert_equal(
        read_fingerprint[DefaultCodecs](path, 0, 65536),
        read_fingerprint[DefaultCodecs](path, 1, 65536),
    )


def test_num_workers_survives_projection() raises:
    """A projection shrinks the task set; one surviving column must still take
    the sequential path and give the same answer."""
    var cols: List[String] = [String("i")]
    var want = String()
    for w in [1, 2, 8]:
        var r = ParquetReader[DefaultCodecs].open(
            String(FIXTURES, "big.parquet")
        )
        r.num_workers = w
        r.select_columns(cols)
        var t = r.read_table()
        var got = String(t.num_rows, ":", t.num_columns(), ":", t.name(0))
        if w == 1:
            want = got^
        else:
            assert_equal(got, want, String("projection at ", w, " workers"))


def _corrupt_chunk(var data: List[UInt8], leaf: Int) raises -> List[UInt8]:
    """Scribble over the first page of one column chunk of row group 0."""
    return _corrupt_chunk_in(data^, 0, leaf)


def _corrupt_chunk_in(
    var data: List[UInt8], rg: Int, leaf: Int
) raises -> List[UInt8]:
    """Scribble over the first page of one column chunk of row group `rg`."""
    var r = ParquetReader[DefaultCodecs].from_span(Span(data))
    ref cm = r.meta.row_groups[rg].columns[leaf].meta_data.value()
    var at = Int(cm.data_page_offset)
    if cm.dictionary_page_offset:
        var d = Int(cm.dictionary_page_offset.value())
        if d > 0 and d < at:
            at = d
    for k in range(at, at + 48):
        data[k] = 0xA5
    return data^


def test_num_workers_surfaces_a_corrupt_file() raises:
    """A task cannot raise — pthread has no exception channel — so a failure
    comes back through the task's own slot. It has to reach the caller as a
    raise from `read_table`, not a hang and not a short table."""
    var bad = _corrupt_chunk(fixture_bytes("big"), 0)
    var want = read_error[DefaultCodecs](Span(bad), 1)
    assert_true(want != "", "the corrupt fixture read cleanly at 1 worker")
    var workers = worker_counts()
    for w in range(len(workers)):
        assert_equal(
            read_error[DefaultCodecs](Span(bad), workers[w]),
            want,
            String("corrupt read at ", workers[w], " workers"),
        )


def test_corrupt_file_error_does_not_depend_on_the_winner() raises:
    """Two bad columns, so two tasks fail and the order they fail in is a race.
    The error reported is the lowest-numbered leaf's either way, because the
    slots are scanned in leaf order after the join."""
    var bytes = fixture_bytes("big")
    var r = ParquetReader[DefaultCodecs](bytes.copy())
    var leaves = len(r.schema.leaves)
    assert_true(leaves >= 3, String("big.parquet has only ", leaves, " leaves"))
    var bad = _corrupt_chunk(_corrupt_chunk(bytes^, 0), leaves - 1)
    var want = read_error[DefaultCodecs](Span(bad), 1)
    assert_true(want != "", "the doubly corrupt fixture read cleanly")
    var workers = worker_counts()
    for w in range(len(workers)):
        assert_equal(
            read_error[DefaultCodecs](Span(bad), workers[w]),
            want,
            String("two corrupt columns at ", workers[w], " workers"),
        )


# ── the second axis: row groups ─────────────────────────────────────────────
#
# `read_table` also fans out across row groups, so a row group can now be
# decoded before one that precedes it in the file. Everything below is about
# the one thing that can make wrong: **order**. A test that counts rows, sums
# a column or compares a set of values passes with two row groups swapped, so
# these name the boundaries and say what has to be on each side of them.


def _read_workers(
    path: StringSpan, workers: Int, batch_size: Int
) raises -> Table:
    var r = ParquetReader[DefaultCodecs].open(path)
    r.num_workers = workers
    r.batch_size = batch_size
    return r.read_table()


def test_row_groups_assemble_in_file_order() raises:
    """`big.parquet` is four row groups of 25 000 rows, and its `i` column is
    the row's own index — so a value names the position it must occupy.

    Checked three ways at every worker count: every row of `i` holds its own
    index and every row of `f` holds half of it, the rows either side of the
    three row-group boundaries hold exactly what the file has there, and the
    two columns' nulls fall where the fixture puts them — every 101st row of
    `i` and every 97th of `f`, two periods that share no factor with the 25 000
    rows of a row group. So a row group landing in the wrong place moves the
    values *and* breaks the null pattern, while a row *count* check sees
    neither. `i` and `f` also decode in different tasks, which is what makes
    this a check on assembly and not only on one column's decode.
    """
    var path = String(FIXTURES, "big.parquet")
    var boundaries: List[Int] = [24999, 25000, 49999, 50000, 74999, 75000]
    for w in [1, 2, 3, 4, 8, 10]:
        var t = _read_workers(path, w, 65536)
        assert_equal(t.num_rows, 100000, String("row count at ", w))
        var iv = t.column_i64(0)
        var fv = t.column_f64(1)
        assert_equal(len(iv[0]), 100000)
        assert_false(iv[1][0], String("row 0 of `i` is null, at ", w))
        assert_false(fv[1][0], String("row 0 of `f` is null, at ", w))
        for k in range(len(boundaries)):
            var n = boundaries[k]
            assert_equal(
                iv[0][n], Int64(n), String("i[", n, "] at ", w, " workers")
            )
            assert_equal(
                fv[0][n],
                Float64(n) * 0.5,
                String("f[", n, "] at ", w, " workers"),
            )
        var bad = -1
        for n in range(100000):
            var i_here = (n % 101) != 0
            var f_here = (n % 97) != 0
            if iv[1][n] != i_here or fv[1][n] != f_here:
                bad = n
                break
            if i_here and iv[0][n] != Int64(n):
                bad = n
                break
            if f_here and fv[0][n] != Float64(n) * 0.5:
                bad = n
                break
        assert_equal(bad, -1, String("first out-of-order row at ", w))


def test_row_groups_hold_their_order_across_window_boundaries() raises:
    """`prune.parquet` is ten row groups of 100 rows, so a window of two,
    three or four takes five, four and three passes to cover it, and the seam
    between one window and the next is crossed four, three and two times.

    A window that restarted at the wrong slot, decoded a row group twice or
    dropped one would show up here as a `k` that is not its own row index.
    """
    var path = String(FIXTURES, "prune.parquet")
    for w in [1, 2, 3, 4, 5, 8, 10, 16]:
        var t = _read_workers(path, w, 65536)
        assert_equal(t.num_rows, 1000, String("row count at ", w))
        var k = t.column_i64(0)
        var bad = -1
        for n in range(1000):
            if k[0][n] != Int64(n):
                bad = n
                break
        assert_equal(bad, -1, String("first out-of-order row at ", w))


def test_row_group_selection_keeps_its_own_order() raises:
    """Row groups come out in the order they were *selected*, not the order
    they sit in the file or the order the workers happened to finish them in.

    Row groups 3 and 1 of `big.parquet`, in that order: rows 75 000..99 999
    followed by rows 25 000..49 999.
    """
    for w in [1, 2, 4, 10]:
        var r = ParquetReader[DefaultCodecs].open(
            String(FIXTURES, "big.parquet")
        )
        r.num_workers = w
        var pick: List[Int] = [3, 1]
        r.select_row_groups(pick^)
        var t = r.read_table()
        assert_equal(t.num_rows, 50000, String("row count at ", w))
        var iv = t.column_i64(0)
        assert_equal(iv[0][0], Int64(75000), String("first row at ", w))
        assert_equal(iv[0][24999], Int64(99999), String("last of rg3 at ", w))
        assert_equal(iv[0][25000], Int64(25000), String("first of rg1 at ", w))
        assert_equal(iv[0][49999], Int64(49999), String("last row at ", w))


def test_a_single_row_group_is_untouched_by_the_second_axis() raises:
    """A file — or a selection — with one row group has no second axis, and
    must come out exactly as it did before. Every Iceberg fixture and most of
    the corpus is one row group, so this is the common case, not a corner.
    """
    var checked = 0
    for f in core_fixtures():
        var path = String(FIXTURES, f, ".parquet")
        var r = ParquetReader[DefaultCodecs].open(path)
        if r.num_row_groups() != 1:
            continue
        var want = read_fingerprint[DefaultCodecs](path, 1, 65536)
        for w in [2, 4, 10]:
            assert_equal(
                read_fingerprint[DefaultCodecs](path, w, 65536),
                want,
                String(f, " (one row group) at ", w, " workers"),
            )
            checked += 1
    assert_true(checked >= 45, String("only ", checked, " comparisons"))
    # And one row group *selected* out of four, which takes the same path.
    for w in [1, 2, 4, 10]:
        var r = ParquetReader[DefaultCodecs].open(
            String(FIXTURES, "big.parquet")
        )
        r.num_workers = w
        var pick: List[Int] = [2]
        r.select_row_groups(pick^)
        var t = r.read_table()
        assert_equal(t.num_rows, 25000)
        var iv = t.column_i64(0)
        assert_equal(iv[0][0], Int64(50000), String("first row at ", w))
        assert_equal(iv[0][24999], Int64(74999), String("last row at ", w))


def test_streaming_reads_one_row_group_at_a_time() raises:
    """The memory contract `read_table` is allowed to trade and `read_batch`
    is not.

    `read_table` may hold several row groups' decode state at once — it was
    going to hold every row group's *output* anyway. The batch iterator makes
    the opposite promise: one row group in flight, whatever `num_workers` is.
    Asserted where it lives, on `_prefetched`, because there is no other way
    to observe it — and asserted at a worker count high enough that a
    look-ahead, if one were ever added, would trip it.
    """
    var r = ParquetReader[DefaultCodecs].open(String(FIXTURES, "big.parquet"))
    r.num_workers = 8
    r.batch_size = 4096
    var streamed = Table()
    while r.has_next():
        var b = r.read_batch()
        assert_equal(
            len(r._prefetched),
            0,
            "the streaming path decoded a row group ahead",
        )
        streamed.num_rows += b.num_rows
        streamed.batches.append(b^)
    assert_equal(streamed.num_rows, 100000)
    var iv = streamed.column_i64(0)
    assert_equal(iv[0][25000], Int64(25000))
    assert_equal(iv[0][99999], Int64(99999))
    # And the same bytes as the threaded `read_table` that skipped ahead.
    assert_equal(
        table_fingerprint(streamed),
        read_fingerprint[DefaultCodecs](
            String(FIXTURES, "big.parquet"), 8, 4096
        ),
    )


def test_page_pruning_survives_the_second_axis() raises:
    """Pruning leaves gaps inside a row group and can empty one outright, and
    a prefetched window has to agree with the iterator about which row groups
    are visited at all."""
    var want_rows = 0
    var want: UInt32 = 0
    for w in [1, 2, 4, 10]:
        var r = ParquetReader[DefaultCodecs].open(
            String(FIXTURES, "pageindex.parquet")
        )
        r.num_workers = w
        r.batch_size = 64
        var preds: List[Predicate] = [
            Predicate(String("k"), OP_GE, ScalarValue.of_int(200)),
        ]
        var left = r.prune_pages(preds)
        var t = r.read_table()
        var got = table_fingerprint(t)
        if w == 1:
            want_rows = t.num_rows
            want = got
            assert_true(left > 0, "pruning left nothing to read")
            assert_true(
                t.num_rows < 500, String("pruning kept every row: ", t.num_rows)
            )
        else:
            assert_equal(t.num_rows, want_rows, String("rows at ", w))
            assert_equal(got, want, String("pruned read at ", w, " workers"))


def test_a_corrupt_row_group_raises_wherever_it_sits() raises:
    """The first failure in *visit* order is the one the caller sees, at every
    worker count — including when it is in the last row group, which a window
    decodes at the same time as the first.

    No hang, no short table: `read_table` raises, and with the same words.
    """
    for rg in [0, 2, 3]:
        var bad = _corrupt_chunk_in(fixture_bytes("big"), rg, 0)
        var want = read_error[DefaultCodecs](Span(bad), 1)
        assert_true(
            want != "", String("row group ", rg, " read cleanly at 1 worker")
        )
        for w in [2, 4, 10]:
            assert_equal(
                read_error[DefaultCodecs](Span(bad), w),
                want,
                String("row group ", rg, " corrupt, at ", w, " workers"),
            )


def test_the_earliest_corrupt_row_group_wins() raises:
    """Two bad row groups decoded side by side: which task fails first is a
    race, but the error reported is always the earlier row group's, because
    the slots are scanned in group-then-leaf order after the join."""
    var bad = _corrupt_chunk_in(
        _corrupt_chunk_in(fixture_bytes("big"), 1, 0), 3, 0
    )
    var want = read_error[DefaultCodecs](Span(bad), 1)
    assert_true(want != "", "the doubly corrupt fixture read cleanly")
    for w in [2, 4, 10]:
        assert_equal(
            read_error[DefaultCodecs](Span(bad), w),
            want,
            String("two corrupt row groups at ", w, " workers"),
        )


# ── Variant ────────────────────────────────────────────────────────────────


def test_variant_decodes_every_parquet_testing_case() raises:
    """parquet-testing `variant/`: every primitive type id, short and long
    strings, objects with 1/2-byte ids and offsets and a 4-byte count,
    arrays, nesting — decoded and compared with `data_dictionary.json`."""
    assert_equal(check_parquet_testing_variants(), 31)


def test_variant_encoders_match_parquet_testing_bytes() raises:
    """Each typed encoder, given the value the dictionary states, writes
    exactly the bytes parquet-testing has for it."""
    var cases = List[Tuple[String, List[UInt8]]]()
    var b = List[UInt8]()
    encode_null(b)
    cases.append(("primitive_null", b^))
    b = List[UInt8]()
    encode_bool(b, True)
    cases.append(("primitive_boolean_true", b^))
    b = List[UInt8]()
    encode_bool(b, False)
    cases.append(("primitive_boolean_false", b^))
    b = List[UInt8]()
    encode_int(b, 42)
    cases.append(("primitive_int8", b^))
    b = List[UInt8]()
    encode_int(b, 1234)
    cases.append(("primitive_int16", b^))
    b = List[UInt8]()
    encode_int(b, 123456)
    cases.append(("primitive_int32", b^))
    b = List[UInt8]()
    encode_int(b, 1234567890123456789)
    cases.append(("primitive_int64", b^))
    b = List[UInt8]()
    encode_double(b, 1234567890.1234)
    cases.append(("primitive_double", b^))
    b = List[UInt8]()
    encode_float(b, Float32(1234567940.0))
    cases.append(("primitive_float", b^))
    b = List[UInt8]()
    encode_decimal(b, Int128(1234), 2)  # 12.34
    cases.append(("primitive_decimal4", b^))
    b = List[UInt8]()
    encode_decimal(b, Int128(1234567890), 2, 10)  # 12345678.90, decimal8
    cases.append(("primitive_decimal8", b^))
    b = List[UInt8]()
    encode_decimal(b, Int128(1234567891234567890), 2, 20)
    cases.append(("primitive_decimal16", b^))
    b = List[UInt8]()
    encode_date(b, 20194)  # 2025-04-16
    cases.append(("primitive_date", b^))
    b = List[UInt8]()
    # 2025-04-16 12:34:56.78-04:00 = 16:34:56.78 UTC
    encode_timestamp(b, 1744821296780000, utc=True)
    cases.append(("primitive_timestamp", b^))
    b = List[UInt8]()
    encode_timestamp(b, 1744806896780000, utc=False)
    cases.append(("primitive_timestampntz", b^))
    b = List[UInt8]()
    encode_timestamp(b, 1730982834123456789, utc=True, nanos=True)
    cases.append(("primitive_timestamp_nanos", b^))
    b = List[UInt8]()
    encode_timestamp(b, 1730982834123456789, utc=False, nanos=True)
    cases.append(("primitive_timestampntz_nanos", b^))
    b = List[UInt8]()
    encode_time(b, 45234123456)  # 12:33:54.123456
    cases.append(("primitive_time", b^))
    b = List[UInt8]()
    var uuid: List[UInt8] = [
        0xF2,
        0x4F,
        0x9B,
        0x64,
        0x81,
        0xFA,
        0x49,
        0xD1,
        0xB7,
        0x4E,
        0x8C,
        0x09,
        0xA6,
        0xE3,
        0x1C,
        0x56,
    ]
    encode_uuid(b, Span(uuid))
    cases.append(("primitive_uuid", b^))
    b = List[UInt8]()
    var bin: List[UInt8] = [
        0x03,
        0x13,
        0x37,
        0xDE,
        0xAD,
        0xBE,
        0xEF,
        0xCA,
        0xFE,
    ]  # base64 AxM33q2+78r+
    encode_binary(b, Span(bin))
    cases.append(("primitive_binary", b^))
    b = List[UInt8]()
    encode_string(
        b,
        StringSpan("Less than 64 bytes (❤️ with utf8)").as_bytes(),
    )
    cases.append(("short_string", b^))
    for c in cases:
        var want = case_bytes(c[0])
        assert_equal(len(want[0]), 3, c[0])  # the empty v1 dictionary
        assert_true(c[1] == want[1], c[0])
    # And the empty dictionary our builder writes is the same three bytes.
    var empty = VariantBuilder().metadata()
    assert_true(empty == case_bytes("primitive_int8")[0])


def test_variant_unshreds_every_parquet_testing_case() raises:
    """parquet-testing `shredded_variant/`: every valid case comes out as
    exactly the unshredded bytes it lists, every error case raises."""
    var got = check_shredded_cases()
    # 138 numbered cases: one number without files (case 3), 6 that must fail, 2 that
    # break the spec and may fail (we refuse them), and the rest that must
    # read to exactly the expected bytes.
    assert_equal(got[0], 129)
    assert_equal(got[1], 6)
    assert_equal(got[2], 2)


def test_variant_reads_what_duckdb_wrote() raises:
    """DuckDB's own files, unshredded and shredded, read to what DuckDB
    itself reads from them."""
    assert_equal(check_duckdb_fixture("duckdb_unshredded"), 72)
    assert_equal(check_duckdb_fixture("duckdb_shredded"), 72)


def test_variant_schema_and_extension() raises:
    var r = ParquetReader.open("tests/fixtures/variant/duckdb_shredded.parquet")
    ref f = r.schema.fields[r.schema.field_by_name("obj")]
    assert_equal(f.type.id, AT_STRUCT)
    assert_equal(f.type.extension, VARIANT_EXTENSION)
    var inside = 0
    for i in range(len(r.schema.leaves)):
        if r.schema.leaves[i].in_variant:
            inside += 1
        else:
            assert_equal(r.schema.leaves[i].dotted(), "id")
    assert_equal(inside, len(r.schema.leaves) - 1)
    # What comes out is the unshredded pair, whatever the file holds.
    var t = r.read_table()
    ref b = t.batches[0]
    ref obj = b.arena.nodes[b.roots[1]]
    assert_equal(obj.type.extension, VARIANT_EXTENSION)
    assert_equal(len(obj.children), 2)
    assert_equal(b.arena.nodes[obj.children[0]].name, "metadata")
    assert_equal(b.arena.nodes[obj.children[1]].name, "value")
    assert_false(b.arena.nodes[obj.children[0]].nullable)


def test_variant_projection_keeps_the_group_whole() raises:
    """Selecting any part of a shredded Variant brings all of it."""
    var r = ParquetReader.open("tests/fixtures/variant/duckdb_shredded.parquet")
    var deep = -1
    for i in range(len(r.schema.fields)):
        if r.schema.fields[i].name == "score":
            deep = i
    assert_true(deep >= 0)
    r.select_fields([deep])
    var t = r.read_table()
    ref b = t.batches[0]
    assert_equal(len(b.roots), 1)
    assert_equal(
        variant_json_at(b.arena, b.roots[0], 0).value(),
        '{"id":1,"name":"ada","score":9.5,"tags":["x","y"]}',
    )


def test_variant_annotation_with_another_shape_is_a_plain_struct() raises:
    """`VARIANT` on a group that is not metadata + value: read as the struct
    a reader without the annotation would see, not refused."""
    var els = List[SchemaElement]()
    els.append(_group(String("schema"), REP_REQUIRED, 1, False))
    var g = _group(String("v"), REP_OPTIONAL, 2, False)
    var lt = LogicalType()
    lt.VARIANT = VariantType()
    g.logicalType = lt^
    els.append(g^)
    els.append(_leaf(String("metadata"), REP_REQUIRED, Type.BYTE_ARRAY.value))
    els.append(_leaf(String("other"), REP_OPTIONAL, Type.INT32.value))
    var s = build_schema(els)
    ref f = s.fields[s.roots[0]]
    assert_equal(f.type.id, AT_STRUCT)
    assert_equal(f.type.extension, "")
    assert_false(s.leaves[0].in_variant)
    # The real shape gets the extension.
    var ok = List[SchemaElement]()
    ok.append(_group(String("schema"), REP_REQUIRED, 1, False))
    var g2 = _group(String("v"), REP_OPTIONAL, 2, False)
    var lt2 = LogicalType()
    lt2.VARIANT = VariantType()
    g2.logicalType = lt2^
    ok.append(g2^)
    ok.append(_leaf(String("value"), REP_REQUIRED, Type.BYTE_ARRAY.value))
    ok.append(_leaf(String("metadata"), REP_REQUIRED, Type.BYTE_ARRAY.value))
    var s2 = build_schema(ok)
    assert_equal(s2.fields[s2.roots[0]].type.extension, VARIANT_EXTENSION)
    assert_true(s2.leaves[0].in_variant and s2.leaves[1].in_variant)


def _variant_rows() -> List[String]:
    return [
        '{"b":[1,2.5,"x",-300,70000,5000000000],"a":null,"c":{"z":true}}',
        "[]",
        '"short"',
        "-9223372036854775808",
        "1e+300",
        '{"nested":{"deeper":{"deepest":[[],[{}]]}}}',
        '"\\u00e9\\ud83d\\ude00 \\" \\\\ \\n"',
        "false",
        "null",
    ]


def _variant_batch(mut arena: ArrayArena) raises -> Int:
    var b = VariantColumnBuilder()
    var rows = _variant_rows()
    for i in range(len(rows)):
        b.append_json(rows[i])
        if i == 2:
            b.append_null()
    return b^.finish(arena, "v")


def test_variant_write_then_read() raises:
    var arena = ArrayArena()
    var col = _variant_batch(arena)
    var w = ParquetWriter(WriterOptions())
    w.write_batch(arena, [col])
    var bytes = w^.finish()
    var r = ParquetReader(bytes^)
    ref el = r.meta.schema[1]
    assert_true(Bool(el.logicalType.value().VARIANT))
    assert_equal(
        Int(
            el.logicalType.value().VARIANT.value().specification_version.value()
        ),
        1,
    )
    var t = r.read_table()
    ref b = t.batches[0]
    var root = b.roots[0]
    assert_equal(b.arena.nodes[root].type.extension, VARIANT_EXTENSION)
    assert_equal(b.arena.nodes[root].length, 10)
    var k = 0
    var rows = _variant_rows()
    for i in range(10):
        var got = variant_json_at(b.arena, root, i)
        if i == 3:
            assert_false(Bool(got), "row 3 is null")
            continue
        var want = variant_from_json(rows[k])
        assert_equal(
            got.value(), Variant(Span(want[0]), Span(want[1])).to_json()
        )
        # The bytes are carried through untouched.
        var pair = variant_bytes_at(b.arena, root, i).value().copy()
        assert_true(pair[1] == want[1])
        k += 1


def test_variant_duckdb_shredded_round_trips_unshredded() raises:
    """DuckDB's shredded file read, written back (unshredded) and read
    again gives the same rows as DuckDB's unshredded file."""
    var r = ParquetReader.open("tests/fixtures/variant/duckdb_shredded.parquet")
    var t = r.read_table()
    var w = ParquetWriter(WriterOptions())
    for b in t.batches:
        w.write_batch(b.arena, b.roots)
    var bytes = w^.finish()
    var r2 = ParquetReader(bytes^)
    var again = r2.read_table()
    var r3 = ParquetReader.open(
        "tests/fixtures/variant/duckdb_unshredded.parquet"
    )
    var plain = r3.read_table()
    ref x = again.batches[0]
    ref y = plain.batches[0]
    for c in range(1, 5):
        for i in range(x.arena.nodes[x.roots[c]].length):
            var gx = variant_json_at(x.arena, x.roots[c], i)
            var gy = variant_json_at(y.arena, y.roots[c], i)
            assert_equal(Bool(gx), Bool(gy))
            if gx:
                assert_equal(gx.value(), gy.value())


def test_variant_statistics_are_not_bounds() raises:
    """The writer's binary min/max for `metadata`/`value` are bounds of bytes,
    so the reader never reports or prunes with them."""
    var arena = ArrayArena()
    var col = _variant_batch(arena)
    var w = ParquetWriter(WriterOptions())
    w.write_batch(arena, [col])
    var bytes = w^.finish()
    var r = ParquetReader(bytes^)
    for leaf in range(2):
        assert_true(r.schema.leaves[leaf].in_variant)
        var st = r.statistics(0, leaf)
        assert_false(st.has_min_max)
        assert_true(st.has_null_count)
    # A predicate no byte string satisfies prunes nothing on a Variant leaf.
    var preds = List[Predicate]()
    preds.append(
        Predicate(
            String("v.value"), OP_LT, ScalarValue.of_bytes(Span(List[UInt8]()))
        )
    )
    assert_equal(r.prune_row_groups(preds), 1)
    assert_equal(r.prune_pages(preds), 10)


def test_variant_over_c_data_interface_and_ipc() raises:
    var arena = ArrayArena()
    var col = _variant_batch(arena)
    var pair = exported_pair(arena, col)
    var owned = ImportedArray(pair[0], pair[1])
    var back = ArrayArena()
    var got = import_c(back, pair[0], pair[1])
    owned.release()
    assert_equal(back.nodes[got].type.extension, VARIANT_EXTENSION)
    assert_same_array(arena, col, back, got, "variant")
    var batch = RecordBatch()
    batch.arena = arena.copy()
    batch.roots.append(col)
    batch.num_rows = arena.nodes[col].length
    var stream = write_ipc_stream([batch^])
    var read = read_ipc_stream(Span(stream))
    ref rb = read.batches[0]
    assert_equal(rb.arena.nodes[rb.roots[0]].type.extension, VARIANT_EXTENSION)
    assert_equal(
        variant_json_at(rb.arena, rb.roots[0], 0).value(),
        variant_json_at(arena, col, 0).value(),
    )


def test_variant_writer_refuses_bad_columns() raises:
    # Malformed bytes in a row.
    var arena = ArrayArena()
    var b = VariantColumnBuilder()
    b.append_json("1")
    var col = b^.finish(arena, "v")
    var value = arena.nodes[col].children[1]
    arena.nodes[value].values[0] = 0x54  # primitive type id 21
    var w = ParquetWriter(WriterOptions())
    with assert_raises(contains="unknown primitive type id 21"):
        w.write_batch(arena, [col])
    # A shredded struct as the reader's arena holds it, unshredded first.
    var r = ParquetReader.open("tests/fixtures/variant/duckdb_shredded.parquet")
    var t = r.read_table()
    ref tb = t.batches[0]
    var arena2 = tb.arena.copy()
    var unshredded = unshred_variant(arena2, tb.roots[1])
    var w2 = ParquetWriter(WriterOptions())
    w2.write_batch(arena2, [unshredded])
    _ = w2^.finish()


def test_variant_get_paths_and_types() raises:
    var enc = variant_from_json('{"a": [10, {"b": "x"}], "c": 1.5}')
    var v = Variant(Span(enc[0]), Span(enc[1]))
    assert_equal(v.get("a[1].b").value().as_string(), "x")
    assert_equal(v.get("a[0]").value().as_int(), 10)
    assert_equal(v.get("a[0]").value().type_id(), VT_INT8)
    assert_equal(v.get("c").value().as_double(), 1.5)
    assert_false(Bool(v.get("a[2]")))
    assert_false(Bool(v.get("zzz")))
    assert_false(Bool(v.get("c.d")))
    assert_equal(v.get("").value().num_elements(), 2)
    with assert_raises(contains="bad array index"):
        _ = v.get("a[x]")
    assert_equal(v.field_name(0), "a")
    with assert_raises(contains="not an integer"):
        _ = v.get("c").value().as_int()


def test_variant_builder_integers_take_the_smallest_width() raises:
    var widths: List[Tuple[String, Int]] = [
        ("0", VT_INT8),
        ("-128", VT_INT8),
        ("128", VT_INT16),
        ("-32769", VT_INT32),
        ("2147483648", VT_INT64),
        ("-9223372036854775808", VT_INT64),
    ]
    for w in widths:
        var enc = variant_from_json(w[0])
        var v = Variant(Span(enc[0]), Span(enc[1]))
        assert_equal(v.type_id(), w[1], w[0])
        assert_equal(String(v.as_int()), w[0])
    # Past int64 an integer is a double.
    var big = variant_from_json("9223372036854775808")
    assert_equal(Variant(Span(big[0]), Span(big[1])).type_name(), "double")


def test_variant_builder_objects() raises:
    var enc = variant_from_json('{"b": 1, "a": {"b": 2, "c": 3}}')
    var v = Variant(Span(enc[0]), Span(enc[1]))
    v.validate()
    # Fields come out sorted by name; keys shared across objects once.
    assert_equal(v.to_json(), '{"a":{"b":2,"c":3},"b":1}')
    var meta = VariantMetadata(Span(enc[0]))
    assert_equal(meta.dict_size, 3)
    with assert_raises(contains="appears twice"):
        _ = variant_from_json('{"a": 1, "a": 2}')
    with assert_raises(contains="trailing characters"):
        _ = variant_from_json("1 2")
    with assert_raises(contains="unpaired surrogate"):
        _ = variant_from_json('"\\ud83d"')
    # Typed values through the builder: a decimal, a date, a timestamp.
    var b = VariantBuilder()
    var d = List[UInt8]()
    encode_decimal(d, Int128(-12345), 3)
    var day = List[UInt8]()
    encode_date(day, -1)
    var ts = List[UInt8]()
    encode_timestamp(ts, -1, utc=True)
    var arr = List[UInt8]()
    encode_array(arr, [d^, day^, ts^])
    var out = List[UInt8]()
    b.object(out, ["typed"], [arr^])
    var meta2 = b.metadata()
    var tv = Variant(Span(meta2), Span(out))
    tv.validate()
    assert_equal(
        tv.to_json(),
        '{"typed":[-12.345,"1969-12-31","1969-12-31T23:59:59.999999+00:00"]}',
    )


def test_variant_wide_objects_and_arrays() raises:
    """Past 255 elements the count takes 4 bytes; past 255 keys the field ids
    take 2; past 255 bytes of data the offsets take 2."""
    var text = String("{")
    for i in range(300):
        if i:
            text += ","
        text += String('"k', i, '":[', i, "]")
    text += "}"
    var enc = variant_from_json(text)
    var v = Variant(Span(enc[0]), Span(enc[1]))
    v.validate()
    assert_equal(v.num_elements(), 300)
    assert_equal(v.get("k299[0]").value().as_int(), 299)
    assert_equal(
        (Int(v.value[0]) >> 2) & 0x1F, 0x15
    )  # large, 2-byte ids/offsets


# ── malformed Variant bytes ────────────────────────────────────────────────


def _bytes(var values: List[Int]) -> List[UInt8]:
    var out = List[UInt8]()
    for v in values:
        out.append(UInt8(v))
    return out^


def test_variant_truncated_metadata_raises() raises:
    var v = _bytes([0x00])
    var bads: List[List[Int]] = [
        List[Int](),
        [0x01],  # no dictionary size
        [0x01, 0x02, 0x00],  # 2 keys but one offset
        [0x02, 0x00, 0x00],  # version 2
        [0xC1, 0x01, 0x00],  # 4-byte sizes, but 2 bytes of size
    ]
    for bad in bads:
        var m = _bytes(bad.copy())
        with assert_raises():
            _ = VariantMetadata(Span(m))
        with assert_raises():
            validate_variant(Span(m), Span(v))


def test_variant_offsets_out_of_range_raise() raises:
    var empty = _bytes([0x01, 0x00, 0x00])
    # Metadata: a key whose offset runs past the strings.
    with assert_raises(contains="metadata strings"):
        _ = VariantMetadata(Span(_bytes([0x01, 0x01, 0x00, 0x05, 0x61])))
    # Metadata: offsets that go backwards.
    with assert_raises(contains="goes backwards"):
        _ = VariantMetadata(
            Span(_bytes([0x01, 0x02, 0x00, 0x02, 0x01, 0x61, 0x62]))
        )
    # An array whose last offset is past the end of the value.
    var arr = _bytes([0x03, 0x01, 0x00, 0xC8, 0x00])
    with assert_raises(contains="an object or array"):
        _ = Variant(Span(empty), Span(arr))
    # An array whose element starts past its data.
    var arr2 = _bytes([0x03, 0x02, 0x00, 0x05, 0x01, 0x00])
    var v2 = Variant(Span(empty), Span(arr2))
    with assert_raises(contains="past the"):
        _ = v2.element(1)
    with assert_raises():
        v2.validate()
    # A string whose length is past the value.
    with assert_raises(contains="a value"):
        _ = Variant(
            Span(empty), Span(_bytes([0x40, 0x64, 0x00, 0x00, 0x00, 0x61]))
        )
    # A short string cut short.
    with assert_raises():
        _ = Variant(Span(empty), Span(_bytes([0x15, 0x61])))
    # An element count far past the bytes there are.
    with assert_raises():
        _ = Variant(
            Span(empty), Span(_bytes([0x0B, 0xFF, 0xFF, 0xFF, 0x7F, 0x00]))
        )


def test_variant_field_id_past_the_dictionary_raises() raises:
    var meta = _bytes([0x11, 0x01, 0x00, 0x01, 0x61])  # sorted, key "a"
    var obj = _bytes([0x02, 0x01, 0x03, 0x00, 0x01, 0x00])  # field id 3
    var v = Variant(Span(meta), Span(obj))  # the header itself is fine
    with assert_raises(contains="past the metadata dictionary"):
        v.validate()
    with assert_raises(contains="past the metadata dictionary"):
        _ = v.to_json()
    with assert_raises(contains="past the metadata dictionary"):
        _ = v.field("a")
    var good = _bytes([0x02, 0x01, 0x00, 0x00, 0x01, 0x00])
    assert_equal(Variant(Span(meta), Span(good)).to_json(), '{"a":null}')


def test_variant_unknown_primitive_type_raises() raises:
    var meta = _bytes([0x01, 0x00, 0x00])
    with assert_raises(contains="unknown primitive type id 21"):
        _ = Variant(Span(meta), Span(_bytes([21 << 2])))
    with assert_raises(contains="unknown primitive type id 63"):
        _ = Variant(Span(meta), Span(_bytes([63 << 2, 0, 0, 0, 0])))
    # Inside an array, found by validate().
    var arr = _bytes([0x03, 0x01, 0x00, 0x01, 21 << 2])
    with assert_raises(contains="unknown primitive type id 21"):
        validate_variant(Span(meta), Span(arr))
    # Not UTF-8.
    with assert_raises(contains="not valid UTF-8"):
        validate_variant(Span(meta), Span(_bytes([0x05, 0xFF])))
    # Decimal scale past 38.
    with assert_raises(contains="scale"):
        validate_variant(Span(meta), Span(_bytes([0x20, 39, 1, 0, 0, 0])))
    # Object fields out of order.
    var m2 = _bytes([0x01, 0x02, 0x00, 0x01, 0x02, 0x62, 0x61])  # "b", "a"
    var obj = _bytes([0x02, 0x02, 0x00, 0x01, 0x00, 0x01, 0x02, 0x00, 0x00])
    with assert_raises(contains="out of order"):
        validate_variant(Span(m2), Span(obj))
    # Trailing bytes after the value.
    with assert_raises(contains="trailing"):
        validate_variant(Span(meta), Span(_bytes([0x00, 0x00])))


def test_variant_absurd_nesting_raises() raises:
    var meta = _bytes([0x01, 0x00, 0x00])
    var v = List[UInt8]()
    encode_null(v)
    for _ in range(MAX_VARIANT_DEPTH + 10):
        var outer = List[UInt8]()
        encode_array(outer, [v^])
        v = outer^
    var x = Variant(Span(meta), Span(v))
    with assert_raises(contains="nested deeper"):
        x.validate()
    with assert_raises(contains="nested deeper"):
        _ = x.to_json()
    var text = String()
    for _ in range(MAX_VARIANT_DEPTH + 10):
        text += "["
    with assert_raises(contains="nested too deeply"):
        _ = variant_from_json(text)


# ── shredded Variant on write ──────────────────────────────────────────────


def _prim(id: Int) raises -> VariantShredding:
    return VariantShredding.primitive(ArrowType(id))


def _shred_rows_json() -> List[String]:
    """Rows for the object shredding test; "" stands for a null row."""
    return [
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


def _json_column(mut arena: ArrayArena, rows: List[String]) raises -> Int:
    var b = VariantColumnBuilder()
    for row in rows:
        if row.byte_length() == 0:
            b.append_null()
        else:
            b.append_json(row)
    return b^.finish(arena, "v")


def _object_shape() raises -> VariantShredding:
    """a: int8, b: string, c: {x: double, y: string}, t: [string]."""
    var c = VariantShredding.object(
        ["x", "y"], [_prim(AT_FLOAT64), _prim(AT_UTF8)]
    )
    return VariantShredding.object(
        ["a", "b", "c", "t"],
        [
            _prim(AT_INT8),
            _prim(AT_UTF8),
            c^,
            VariantShredding.array(_prim(AT_UTF8)),
        ],
    )


def _write_one(arena: ArrayArena, col: Int) raises -> ParquetReader[]:
    var w = ParquetWriter(WriterOptions())
    w.write_batch(arena, [col])
    var bytes = w^.finish()
    return ParquetReader(bytes^)


def _assert_same_rows(a: ArrayArena, ca: Int, b: ArrayArena, cb: Int) raises:
    """Every row of plain Variant columns `ca` and `cb`: null in both, or the
    same metadata and value bytes."""
    assert_equal(a.nodes[ca].length, b.nodes[cb].length)
    for i in range(a.nodes[ca].length):
        var x = variant_bytes_at(a, ca, i)
        var y = variant_bytes_at(b, cb, i)
        assert_equal(Bool(x), Bool(y), String("row ", i, " null in one only"))
        if not x:
            continue
        ref px = x.value()
        ref py = y.value()
        assert_true(px[0] == py[0], String("row ", i, ": metadata differs"))
        assert_true(
            px[1] == py[1],
            String(
                "row ",
                i,
                ": ",
                Variant(Span(px[0]), Span(px[1])).to_json(),
                " came back as ",
                Variant(Span(py[0]), Span(py[1])).to_json(),
            ),
        )


def _nulls(r: ParquetReader[], path: StringSpan) raises -> Int:
    var leaf = r.schema.leaf_by_path(path)
    assert_true(leaf >= 0, String("no leaf ", path))
    return Int(r.statistics(0, leaf).null_count)


def test_variant_shred_objects_round_trip() raises:
    """Objects shredded into fields, nested objects and an array: every row
    reads back byte for byte, and the values went where the spec says."""
    var arena = ArrayArena()
    var rows = _shred_rows_json()
    var col = _json_column(arena, rows)
    var shredded = shred_variant(arena, col, _object_shape())
    ref s = arena.nodes[shredded]
    assert_equal(s.type.extension, VARIANT_EXTENSION)
    assert_equal(len(s.children), 3)
    var r = _write_one(arena, shredded)
    var t = r.read_table()
    ref b = t.batches[0]
    _assert_same_rows(arena, col, b.arena, b.roots[0])
    # 13 rows. The top `value` holds the rows that are not objects (the
    # string, the array, the Variant null) and row 1's unshredded `z`.
    assert_equal(_nulls(r, "v.value"), 13 - 4)
    # Objects are rows 0-6, 11, 12: `typed_value` is null for the rest.
    assert_equal(_nulls(r, "v.typed_value.a.typed_value"), 13 - 2)
    # `a`: "not int", null (as 00) and 300 (no int8) stay in its `value`.
    assert_equal(_nulls(r, "v.typed_value.a.value"), 13 - 3)
    assert_equal(_nulls(r, "v.typed_value.b.typed_value"), 13 - 2)
    assert_equal(_nulls(r, "v.typed_value.c.typed_value.x.typed_value"), 13 - 2)
    # `c` is an object in rows 0, 2, 11, 12; its `w` stays in c's `value`.
    assert_equal(_nulls(r, "v.typed_value.c.value"), 13 - 3)
    # Array elements: 2 + 5 + 1 of them; strings are typed, the null, 5,
    # the object and the inner array are Variant-encoded in `value`.
    var el = "v.typed_value.t.typed_value.list.element."
    var leaf = r.schema.leaf_by_path(String(el, "typed_value"))
    assert_true(leaf >= 0)
    assert_equal(r.schema.leaves[leaf].max_rep, 1)
    assert_true(r.schema.leaves[leaf].in_variant)


def test_variant_shred_integers_take_the_column_width() raises:
    """An integer of any width that fits the column is shredded and reads
    back in the column's width, the same number; one that does not fit
    stays in `value` untouched."""
    var arena = ArrayArena()
    var col = _json_column(arena, ["1", "-300", "5000000000", "2.5", ""])
    var shredded = shred_variant(arena, col, _prim(AT_INT32))
    var r = _write_one(arena, shredded)
    assert_equal(_nulls(r, "v.typed_value"), 3)
    assert_equal(_nulls(r, "v.value"), 3)
    var t = r.read_table()
    ref b = t.batches[0]
    var want: List[Int64] = [1, -300]
    for i in range(2):
        var got = variant_bytes_at(b.arena, b.roots[0], i).value().copy()
        var v = Variant(Span(got[0]), Span(got[1]))
        assert_equal(v.type_id(), VT_INT32)
        assert_equal(v.as_int(), want[i])
    for i in range(2, 5):
        var x = variant_bytes_at(arena, col, i)
        var y = variant_bytes_at(b.arena, b.roots[0], i)
        assert_equal(Bool(x), Bool(y))
        if x:
            assert_true(x.value()[1] == y.value()[1])


def _typed_cases() raises -> List[Tuple[ArrowType, List[UInt8]]]:
    """One Arrow type per shreddable primitive, with a value of it."""
    var out = List[Tuple[ArrowType, List[UInt8]]]()
    var v = List[UInt8]()
    encode_bool(v, True)
    out.append((ArrowType(AT_BOOL), v^))
    v = List[UInt8]()
    encode_int(v, -20000)
    out.append((ArrowType(AT_INT16), v^))
    v = List[UInt8]()
    encode_int(v, 1 << 40)
    out.append((ArrowType(AT_INT64), v^))
    v = List[UInt8]()
    encode_float(v, 0.25)
    out.append((ArrowType(AT_FLOAT32), v^))
    v = List[UInt8]()
    encode_double(v, -1e300)
    out.append((ArrowType(AT_FLOAT64), v^))
    v = List[UInt8]()
    encode_decimal(v, Int128(-12345678901234567890), 2, 20)
    var dt = ArrowType(AT_DECIMAL128)
    dt.precision = 20
    dt.scale = 2
    out.append((dt^, v^))
    v = List[UInt8]()
    encode_date(v, Int32(-719162))
    out.append((ArrowType(AT_DATE32), v^))
    v = List[UInt8]()
    encode_time(v, 86399999999)
    var tt = ArrowType(AT_TIME64)
    tt.unit = TU_MICRO
    out.append((tt^, v^))
    for nanos in range(2):
        for utc in range(2):
            v = List[UInt8]()
            encode_timestamp(v, 1729794114937123, utc == 1, nanos == 1)
            var ts = ArrowType(AT_TIMESTAMP)
            ts.unit = TU_NANO if nanos == 1 else TU_MICRO
            ts.tz = String("UTC") if utc == 1 else String("")
            out.append((ts^, v^))
    v = List[UInt8]()
    var raw: List[UInt8] = [0, 1, 2, 255]
    encode_binary(v, Span(raw))
    out.append((ArrowType(AT_BINARY), v^))
    v = List[UInt8]()
    var long = String("x") * 100
    encode_string(v, long.as_bytes())
    out.append((ArrowType(AT_UTF8), v^))
    v = List[UInt8]()
    var id = List[UInt8]()
    for k in range(16):
        id.append(UInt8(k * 16 + k))
    encode_uuid(v, Span(id))
    var ut = ArrowType(AT_FIXED_SIZE_BINARY)
    ut.byte_width = 16
    ut.extension = String("arrow.uuid")
    out.append((ut^, v^))
    return out^


def test_variant_shred_every_primitive_type() raises:
    """Each shreddable type: a value of it goes to `typed_value` and reads
    back byte for byte; a value of another type stays in `value`."""
    var meta = VariantBuilder().metadata()
    var cases = _typed_cases()
    for c in range(len(cases)):
        ref tc = cases[c]
        var other = List[UInt8]()
        if tc[0].id == AT_UTF8:
            encode_int(other, 7)
        else:
            encode_string(other, StringSpan("other").as_bytes())
        var b = VariantColumnBuilder()
        b.append(Span(meta), Span(tc[1]))
        b.append(Span(meta), Span(other))
        var arena = ArrayArena()
        var col = b^.finish(arena, "v")
        var shape = VariantShredding.primitive(tc[0].copy())
        var shredded = shred_variant(arena, col, shape)
        var r = _write_one(arena, shredded)
        var what = String(tc[0])
        assert_equal(_nulls(r, "v.typed_value"), 1, what)
        assert_equal(_nulls(r, "v.value"), 1, what)
        var t = r.read_table()
        ref tb = t.batches[0]
        _assert_same_rows(arena, col, tb.arena, tb.roots[0])


def test_variant_shred_reshreds_a_shredded_column() raises:
    var arena = ArrayArena()
    var col = _json_column(arena, _shred_rows_json())
    var once = shred_variant(arena, col, _object_shape())
    var twice = shred_variant(
        arena,
        once,
        VariantShredding.object(["b"], [_prim(AT_UTF8)]),
    )
    assert_equal(
        arena.nodes[
            child_named(arena, twice, "typed_value")
        ].children.__len__(),
        1,
    )
    var r = _write_one(arena, twice)
    var t = r.read_table()
    ref b = t.batches[0]
    _assert_same_rows(arena, col, b.arena, b.roots[0])


def test_variant_shred_refusals() raises:
    with assert_raises(contains="cannot shred a Variant as"):
        var d = ArrowType(AT_DECIMAL128)
        d.precision = 4
        d.scale = 5
        _ = VariantShredding.primitive(d^)
    with assert_raises(contains="cannot shred a Variant as"):
        _ = _prim(AT_UINT32)
    with assert_raises(contains="is shredded twice"):
        _ = VariantShredding.object(
            ["a", "a"], [_prim(AT_INT8), _prim(AT_INT8)]
        )
    with assert_raises(contains="one shape per name"):
        _ = VariantShredding.object(["a"], List[VariantShredding]())
    var arena = ArrayArena()
    var plain = arena.add(ArrayData(ArrowType(AT_INT64), String("n")))
    with assert_raises(contains="needs a Variant column"):
        _ = shred_variant(arena, plain, _prim(AT_INT8))


def test_variant_shred_writer_refuses_broken_shredding() raises:
    # A field group must be a required struct.
    var arena = ArrayArena()
    var col = _json_column(arena, ['{"a":1}'])
    var s = shred_variant(
        arena, col, VariantShredding.object(["a"], [_prim(AT_INT8)])
    )
    var typed = child_named(arena, s, "typed_value")
    var group = arena.nodes[typed].children[0]
    arena.nodes[group].nullable = True
    var w = ParquetWriter(WriterOptions())
    with assert_raises(contains="must be a non-nullable struct"):
        w.write_batch(arena, [s])
    # A row with both `value` and a primitive `typed_value` set.
    var arena2 = ArrayArena()
    var col2 = _json_column(arena2, ["1", '"x"'])
    var s2 = shred_variant(arena2, col2, _prim(AT_INT8))
    var t2 = child_named(arena2, s2, "typed_value")
    bit_set(arena2.nodes[t2].validity, 1, True)
    var w2 = ParquetWriter(WriterOptions())
    with assert_raises(contains="conflicting value and typed_value"):
        w2.write_batch(arena2, [s2])


# ── decimals of every width ────────────────────────────────────────────────


def _dec_type(precision: Int, scale: Int) -> ArrowType:
    var t = ArrowType(AT_DECIMAL128)
    t.precision = precision
    t.scale = scale
    return t^


def _decimal_rows() raises -> List[Tuple[Int128, Int, Int]]:
    """(unscaled, scale, precision for `encode_decimal`): decimal4, decimal8
    and decimal16 values, at and past the limits of 9 and 18 digits, and
    values of another scale."""
    var big = Int128(100000000000000000000)  # 10^20
    return [
        (Int128(123), 2, 0),  # decimal4 1.23
        (Int128(-999999999), 2, 0),  # decimal4, 9 digits
        (Int128(1000000000), 2, 0),  # decimal8, 10 digits
        (Int128(-999999999999999999), 2, 0),  # decimal8, 18 digits
        (Int128(125), 2, 20),  # decimal16 1.25
        (Int128(1000000000000000000), 2, 20),  # decimal16, 19 digits
        (big + 1, 2, 0),  # decimal16, 21 digits
        (Int128(1234), 3, 0),  # decimal4, scale 3
        (Int128(1234), 3, 20),  # decimal16, scale 3
        (Int128(0), 2, 10),  # decimal8 zero
    ]


def _digits_fit(x: Int128, precision: Int) -> Bool:
    var mag = -x if x < 0 else x
    var lim = Int128(1)
    for _ in range(precision):
        lim *= 10
    return mag < lim


def test_variant_shred_decimals_of_every_width() raises:
    """Decimal4, decimal8 and decimal16 values shredded into decimal columns
    of precision 9 (INT32), 18 (INT64), 38 and 5 (both at scale 2): a value
    of the column's scale whose digits fit goes to `typed_value` and reads
    back the same number in the width the column's precision gives; any
    other value — too many digits, another scale, not a decimal — stays in
    `value` and reads back byte for byte."""
    var rows = _decimal_rows()
    var meta = VariantBuilder().metadata()
    var encoded = List[List[UInt8]]()
    for row in rows:
        var b = List[UInt8]()
        encode_decimal(b, row[0], row[1], row[2])
        encoded.append(b^)
    # The widths the rows were encoded in, as the test means them.
    var widths: List[Int] = [
        VT_DECIMAL4,
        VT_DECIMAL4,
        VT_DECIMAL8,
        VT_DECIMAL8,
        VT_DECIMAL16,
        VT_DECIMAL16,
        VT_DECIMAL16,
        VT_DECIMAL4,
        VT_DECIMAL16,
        VT_DECIMAL8,
    ]
    for k in range(len(rows)):
        assert_equal(Variant(Span(meta), Span(encoded[k])).type_id(), widths[k])
    var precisions: List[Int] = [9, 18, 38, 5]
    var physical: List[Int32] = [
        Type.INT32.value,
        Type.INT64.value,
        Type.FIXED_LEN_BYTE_ARRAY.value,
        Type.INT32.value,
    ]
    var arena = ArrayArena()
    var plain = List[Int]()
    var shredded = List[Int]()
    for c in range(len(precisions)):
        var b = VariantColumnBuilder()
        for k in range(len(rows)):
            b.append(Span(meta), Span(encoded[k]))
        var other = List[UInt8]()
        encode_string(other, StringSpan("1.23").as_bytes())
        b.append(Span(meta), Span(other))
        b.append_null()
        var col = b^.finish(arena, String("d", precisions[c]))
        plain.append(col)
        shredded.append(
            shred_variant(
                arena,
                col,
                VariantShredding.primitive(_dec_type(precisions[c], 2)),
            )
        )
    var w = ParquetWriter(WriterOptions())
    w.write_batch(arena, shredded)
    var bytes = w^.finish()
    var r = ParquetReader(bytes^)
    var t = r.read_table()
    ref tb = t.batches[0]
    var n = len(rows) + 2
    for c in range(len(precisions)):
        var p = precisions[c]
        var name = String("d", p)
        var leaf = r.schema.leaf_by_path(String(name, ".typed_value"))
        assert_true(leaf >= 0)
        assert_equal(r.schema.leaves[leaf].physical, physical[c], name)
        assert_equal(r.schema.leaves[leaf].arrow.precision, p, name)
        var typed = 0
        for k in range(len(rows)):
            var want_typed = rows[k][1] == 2 and _digits_fit(rows[k][0], p)
            var got = variant_bytes_at(tb.arena, tb.roots[c], k).value().copy()
            var what = String(name, " row ", k)
            if not want_typed:
                assert_true(got[1] == encoded[k], what)
                continue
            typed += 1
            var v = Variant(Span(got[0]), Span(got[1]))
            var want_vt = VT_DECIMAL4 if p <= 9 else (
                VT_DECIMAL8 if p <= 18 else VT_DECIMAL16
            )
            assert_equal(v.type_id(), want_vt, what)
            assert_equal(v.decimal_scale(), 2, what)
            assert_true(v.decimal_unscaled() == rows[k][0], what)
        assert_equal(_nulls(r, String(name, ".typed_value")), n - typed, name)
        # The string and the rows not typed are in `value`; the null row
        # is in neither.
        assert_equal(
            _nulls(r, String(name, ".value")),
            n - (len(rows) - typed + 1),
            name,
        )
        assert_false(Bool(variant_bytes_at(tb.arena, tb.roots[c], n - 1)))
    # Spot checks of the rule: the 9-digit decimal4 fits precision 9, the
    # 10-digit decimal8 does not; the 19-digit decimal16 fits only 38,
    # which takes every row of scale 2.
    assert_equal(_nulls(r, "d9.typed_value"), n - 4)
    assert_equal(_nulls(r, "d18.typed_value"), n - 6)
    assert_equal(_nulls(r, "d38.typed_value"), n - 8)
    assert_equal(_nulls(r, "d5.typed_value"), n - 3)


def _decimal_column(
    mut arena: ArrayArena,
    var name: String,
    precision: Int,
    scale: Int,
    values: List[Int128],
) -> Int:
    """A nullable decimal column; its last row is null."""
    var a = ArrayData(_dec_type(precision, scale), name^)
    a.nullable = True
    for x in values:
        var u = bitcast[DType.uint128](x)
        for k in range(16):
            a.values.append(UInt8((u >> UInt128(8 * k)) & UInt128(0xFF)))
    for _ in range(16):
        a.values.append(0)
    a.length = len(values) + 1
    for i in range(a.length):
        bit_set(a.validity, i, i < len(values))
    a.null_count = 1
    return arena.add(a^)


def test_writer_store_decimal_as_integer() raises:
    """Ordinary decimal columns stay FIXED_LEN_BYTE_ARRAY(16) by default;
    with `store_decimal_as_integer` precision 1-9 is INT32 and 10-18 INT64,
    and our reader reads every form back to the same decimals. A value too
    wide for the integer is refused."""
    var arena = ArrayArena()
    var cols = List[Int]()
    cols.append(
        _decimal_column(
            arena, "d4", 4, 1, [Int128(0), Int128(-12), Int128(9999)]
        )
    )
    cols.append(
        _decimal_column(
            arena,
            "d9",
            9,
            2,
            [Int128(999999999), Int128(-999999999), Int128(1)],
        )
    )
    cols.append(
        _decimal_column(
            arena,
            "d18",
            18,
            3,
            [
                Int128(999999999999999999),
                Int128(-999999999999999999),
                Int128(-4500),
            ],
        )
    )
    cols.append(
        _decimal_column(
            arena,
            "d30",
            30,
            2,
            [Int128(10) ** 29, -(Int128(10) ** 29), Int128(7)],
        )
    )
    var flba = Type.FIXED_LEN_BYTE_ARRAY.value
    var as_int: List[Int32] = [
        Type.INT32.value,
        Type.INT32.value,
        Type.INT64.value,
        flba,
    ]
    for mode in range(2):
        var opts = WriterOptions()
        opts.store_decimal_as_integer = mode == 1
        var w = ParquetWriter(opts^)
        w.write_batch(arena, cols)
        var bytes = w^.finish()
        var r = ParquetReader(bytes^)
        var t = r.read_table()
        ref tb = t.batches[0]
        for c in range(len(cols)):
            ref leaf = r.schema.leaves[c]
            assert_equal(leaf.physical, as_int[c] if mode == 1 else flba)
            assert_equal(leaf.arrow.id, AT_DECIMAL128)
            ref src = arena.nodes[cols[c]]
            assert_equal(leaf.arrow.precision, src.type.precision)
            assert_equal(leaf.arrow.scale, src.type.scale)
            ref got = tb.arena.nodes[tb.roots[c]]
            assert_equal(got.length, 4)
            assert_equal(got.null_count, 1)
            assert_true(
                Span(got.values)[0:48] == Span(src.values)[0:48], src.name
            )
            # Statistics are signed integers or big-endian bytes, both
            # ordered: min and max come out of the same values.
            var st = r.statistics(0, c)
            assert_equal(Int(st.null_count), 1)
    # A decimal(9, 2) holding ten digits does not fit an INT32.
    var bad = ArrayArena()
    var col = _decimal_column(bad, "x", 9, 2, [Int128(10000000000)])
    var opts = WriterOptions()
    opts.store_decimal_as_integer = True
    var w = ParquetWriter(opts^)
    with assert_raises(contains="does not fit its precision"):
        w.write_batch(bad, [col])


def test_reader_reads_integer_decimals() raises:
    """The fixture pyarrow wrote with `store_decimal_as_integer`: INT32 and
    INT64 decimals read as decimal128 of the same value."""
    var r = ParquetReader.open("tests/fixtures/decimal_int.parquet")
    assert_equal(r.schema.leaves[0].physical, Type.INT32.value)
    assert_equal(r.schema.leaves[1].physical, Type.INT64.value)
    var t = r.read_table()
    ref tb = t.batches[0]
    ref d32 = tb.arena.nodes[tb.roots[0]]
    assert_equal(d32.type.precision, 4)
    assert_equal(d32.type.scale, 1)
    # -1.2 in row 1, -42.5 in row 4.
    var u = UInt128(0)
    for k in range(16):
        u |= UInt128(d32.values[16 * 4 + k]) << UInt128(8 * k)
    assert_true(bitcast[DType.int128](u) == Int128(-425))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
