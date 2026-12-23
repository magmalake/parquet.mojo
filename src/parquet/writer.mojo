"""`ParquetWriter` — write Arrow arrays back out as a Parquet file.

The writer takes exactly what the reader produces: an `ArrayArena` and the
indices of the top-level arrays in it. That makes a round trip one line, and it
means anything the reader can decode, the writer can write back.

```mojo
from parquet import ParquetReader, ParquetWriter, WriterOptions

var r = ParquetReader.open("in.parquet")
var t = r.read_table()

var opts = WriterOptions()
opts.codec = CompressionCodec.SNAPPY.value
var w = ParquetWriter(opts^)
for b in t.batches:
    w.write_batch(b.arena, b.roots)
var bytes = w^.finish()
```

A file does not have to be held whole: `write_batch_to` hands each row group to
a `ByteSink` as soon as it is encoded, and `finish_to` writes the page indexes
and footer and returns the `FileMetaData` it wrote, so the caller has every
chunk's sizes and statistics without reading the file back.

```mojo
var sink = FileSink("out.parquet")
var w = ParquetWriter(WriterOptions())
for b in t.batches:
    w.write_batch_to(b.arena, b.roots, sink)
var written = w^.finish_to(sink)   # written.metadata, written.file_size
sink.close()
```

`WriterOptions.num_workers` encodes the pages of a row group on that many
threads; the bytes are the same at any setting.

What it writes: Parquet 2.6 metadata with v1 data pages, `PLAIN` and
`RLE_DICTIONARY` values, `RLE` levels, three-level lists, `key_value` maps,
structs, field ids, per-chunk statistics with the sort order each logical type
requires, an `OffsetIndex` and a `ColumnIndex` per chunk, a bloom filter for
each column in `WriterOptions.bloom_filters`, and key/value metadata. Decimals go out as `FIXED_LEN_BYTE_ARRAY(16)`, which is legal for
every precision Arrow can hold; with `WriterOptions.store_decimal_as_integer`
those of precision 1 to 9 go out as `INT32` and 10 to 18 as `INT64`. A
shredded Variant's `typed_value` decimals always do, as the shredding spec
requires.
"""

from arrow_mlake.arrow import (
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
    AT_LARGE_BINARY,
    AT_LARGE_LIST,
    AT_LARGE_UTF8,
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
    TU_MICRO,
    TU_MILLI,
    TU_NANO,
    ArrayArena,
    ArrayData,
    ArrowType,
    bit_get,
)
from parquet.bloom import BloomFilter, BloomFilterOptions, bloom_filter_bytes
from parquet.codec import CodecSet, DefaultCodecs
from parquet.encoding import (
    PK_BOOL,
    PK_FIXED,
    PK_VAR,
    PhysBuffer,
    physical_kind,
    physical_width,
)
from parquet.rle_encode import encode_hybrid, encode_levels
from parquet.stats import compare_bytes
from parquet.variant import VARIANT_EXTENSION
from parquet.variant_arrow import check_variant_for_write, check_variant_values
from std.memory import bitcast
from std.sys import size_of
from threads import num_cpus, parallel_for
from thrift import (
    BoundaryOrder,
    ColumnChunk,
    ColumnIndex,
    ColumnMetaData,
    CompressionCodec,
    ConvertedType,
    DataPageHeader,
    DateType,
    DecimalType,
    DictionaryPageHeader,
    Encoding,
    FieldRepetitionType,
    FileMetaData,
    Float16Type,
    IntType,
    JsonType,
    KeyValue,
    ListType,
    LogicalType,
    MapType,
    MicroSeconds,
    MilliSeconds,
    NanoSeconds,
    OffsetIndex,
    PageHeader,
    TCompactProtocolWriter,
    PageLocation,
    PageType,
    RowGroup,
    SchemaElement,
    Statistics,
    StringType,
    TimeType,
    TimeUnit,
    TimestampType,
    Type,
    UUIDType,
    VariantType,
    write_footer,
    write_footer_trailer,
)

comptime WN_PRIM = 0
comptime WN_LIST = 1
comptime WN_MAP = 2
comptime WN_STRUCT = 3

comptime CREATED_BY_PREFIX = "parquet.mojo version "
"""What `ParquetReader.dictionary_range` recognises this writer by: a chunk it
gave a dictionary has only dictionary-encoded data pages (`_ChunkPlan.use_dict`
is per chunk), which its footer does not say. A writer that falls back to
`PLAIN` part way through a chunk needs `encoding_stats` and another prefix."""
comptime CREATED_BY = "parquet.mojo version 0.3.1"


struct WriterOptions(Copyable, Defaultable, Movable):
    """How to write. Every field has a sensible default."""

    var codec: Int32
    var row_group_size: Int
    var data_page_size: Int
    """Target *uncompressed* bytes of values per data page."""
    var use_dictionary: Bool
    var compression_level: Int
    """The codec's compression level, where the codec has one (ZSTD: 1 to 22).
    `0`, the default, is the codec's own default. A higher level is slower to
    write and smaller; reading is unaffected. Ignored by codecs without
    levels."""
    var write_statistics: Bool
    var write_page_index: Bool
    var created_by: String
    var store_decimal_as_integer: Bool
    """Write `decimal128` columns of precision 1 to 9 as `INT32` and 10 to 18
    as `INT64`, rather than `FIXED_LEN_BYTE_ARRAY(16)`. Off by default. The
    column is annotated `DECIMAL(precision, scale)` either way. Decimals in a
    shredded Variant's `typed_value` use the integer types whatever this
    says, as the shredding spec requires."""
    var num_workers: Int
    """Threads that encode a row group: `1` (the default) encodes on the
    calling thread, `0` means one per core.

    One budget, as on the reader: a row group is encoded in two fan-outs one
    after the other — the per-column plan, then every page of every column —
    each a single `parallel_for` of at most this many threads, never one
    nested in another. The output is byte-identical at every setting.
    """
    var bloom_filters: List[BloomFilterOptions]
    """The columns to write a bloom filter for, in every row group. None by
    default. A name that is not a leaf column, or is a `BOOLEAN` one, is an
    error. The filters are written together after the last row group, so the
    writer holds them until then. A chunk with no non-null value gets none.
    """

    def __init__(out self):
        self.codec = CompressionCodec.SNAPPY.value
        self.row_group_size = 1 << 20
        self.data_page_size = 1 << 20
        self.use_dictionary = True
        self.compression_level = 0
        self.write_statistics = True
        self.write_page_index = True
        self.created_by = String(CREATED_BY)
        self.store_decimal_as_integer = False
        self.num_workers = 1
        self.bloom_filters = List[BloomFilterOptions]()

    def __init__(out self, *, copy: Self):
        self.codec = copy.codec
        self.row_group_size = copy.row_group_size
        self.data_page_size = copy.data_page_size
        self.use_dictionary = copy.use_dictionary
        self.compression_level = copy.compression_level
        self.write_statistics = copy.write_statistics
        self.write_page_index = copy.write_page_index
        self.created_by = copy.created_by.copy()
        self.store_decimal_as_integer = copy.store_decimal_as_integer
        self.num_workers = copy.num_workers
        self.bloom_filters = copy.bloom_filters.copy()

    def __init__(out self, *, deinit move: Self):
        self.codec = move.codec
        self.row_group_size = move.row_group_size
        self.data_page_size = move.data_page_size
        self.use_dictionary = move.use_dictionary
        self.compression_level = move.compression_level
        self.write_statistics = move.write_statistics
        self.write_page_index = move.write_page_index
        self.created_by = move.created_by^
        self.store_decimal_as_integer = move.store_decimal_as_integer
        self.num_workers = move.num_workers
        self.bloom_filters = move.bloom_filters^


struct WNode(Copyable, Defaultable, Movable):
    """One node of the tree the writer walks, mirroring the Arrow field tree."""

    var name: String
    var kind: Int
    var arrow: ArrowType
    var nullable: Bool
    var field_id: Int32
    var children: List[Int]
    var def_level: Int
    var rep_level: Int
    var elem_def_level: Int
    var elem_rep_level: Int
    var leaf: Int

    def __init__(out self):
        self.name = String()
        self.kind = WN_PRIM
        self.arrow = ArrowType()
        self.nullable = True
        self.field_id = -1
        self.children = List[Int]()
        self.def_level = 0
        self.rep_level = 0
        self.elem_def_level = 0
        self.elem_rep_level = 0
        self.leaf = -1

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.kind = copy.kind
        self.arrow = copy.arrow.copy()
        self.nullable = copy.nullable
        self.field_id = copy.field_id
        self.children = copy.children.copy()
        self.def_level = copy.def_level
        self.rep_level = copy.rep_level
        self.elem_def_level = copy.elem_def_level
        self.elem_rep_level = copy.elem_rep_level
        self.leaf = copy.leaf

    def __init__(out self, *, deinit move: Self):
        self.name = move.name^
        self.kind = move.kind
        self.arrow = move.arrow^
        self.nullable = move.nullable
        self.field_id = move.field_id
        self.children = move.children^
        self.def_level = move.def_level
        self.rep_level = move.rep_level
        self.elem_def_level = move.elem_def_level
        self.elem_rep_level = move.elem_rep_level
        self.leaf = move.leaf


struct WLeaf(Copyable, Defaultable, Movable):
    """A column the writer will produce chunks for."""

    var path: List[String]
    var arrow: ArrowType
    var physical: Int32
    var type_length: Int
    var max_def: Int
    var max_rep: Int
    var field_id: Int32

    def __init__(out self):
        self.path = List[String]()
        self.arrow = ArrowType()
        self.physical = 0
        self.type_length = 0
        self.max_def = 0
        self.max_rep = 0
        self.field_id = -1

    def __init__(out self, *, copy: Self):
        self.path = copy.path.copy()
        self.arrow = copy.arrow.copy()
        self.physical = copy.physical
        self.type_length = copy.type_length
        self.max_def = copy.max_def
        self.max_rep = copy.max_rep
        self.field_id = copy.field_id

    def __init__(out self, *, deinit move: Self):
        self.path = move.path^
        self.arrow = move.arrow^
        self.physical = move.physical
        self.type_length = move.type_length
        self.max_def = move.max_def
        self.max_rep = move.max_rep
        self.field_id = move.field_id


def physical_for(t: ArrowType) raises -> Tuple[Int32, Int]:
    """The Parquet physical type and `type_length` for an Arrow type."""
    var i = t.id
    if i == AT_BOOL:
        return (Type.BOOLEAN.value, 0)
    if (
        i == AT_INT8
        or i == AT_INT16
        or i == AT_INT32
        or i == AT_UINT8
        or i == AT_UINT16
        or i == AT_UINT32
        or i == AT_DATE32
        or i == AT_TIME32
    ):
        return (Type.INT32.value, 0)
    if i == AT_INT64 or i == AT_UINT64 or i == AT_TIME64 or i == AT_TIMESTAMP:
        return (Type.INT64.value, 0)
    if i == AT_FLOAT32:
        return (Type.FLOAT.value, 0)
    if i == AT_FLOAT64:
        return (Type.DOUBLE.value, 0)
    if i == AT_FLOAT16:
        return (Type.FIXED_LEN_BYTE_ARRAY.value, 2)
    if i == AT_DECIMAL128:
        return (Type.FIXED_LEN_BYTE_ARRAY.value, 16)
    if i == AT_FIXED_SIZE_BINARY:
        return (Type.FIXED_LEN_BYTE_ARRAY.value, t.byte_width)
    if (
        i == AT_UTF8
        or i == AT_BINARY
        or i == AT_LARGE_UTF8
        or i == AT_LARGE_BINARY
    ):
        return (Type.BYTE_ARRAY.value, 0)
    raise Error(String("parquet.writer: cannot write Arrow type ", String(t)))


def _integer_decimal_physical(t: ArrowType) raises -> Tuple[Int32, Int]:
    """`INT32` for a decimal of precision up to 9, `INT64` up to 18, and what
    `physical_for` says above that."""
    if t.precision >= 1 and t.precision <= 9:
        return (Type.INT32.value, 0)
    if t.precision >= 10 and t.precision <= 18:
        return (Type.INT64.value, 0)
    return physical_for(t)


def _time_unit(unit: Int) -> TimeUnit:
    var u = TimeUnit()
    if unit == TU_MILLI:
        u.MILLIS = MilliSeconds()
    elif unit == TU_NANO:
        u.NANOS = NanoSeconds()
    else:
        u.MICROS = MicroSeconds()
    return u^


def annotate(mut el: SchemaElement, t: ArrowType) raises:
    """Give a `SchemaElement` the LogicalType and ConvertedType of `t`."""
    var i = t.id
    var lt = LogicalType()
    if i == AT_INT8 or i == AT_INT16 or i == AT_INT32 or i == AT_INT64:
        var bits = 8 * t.fixed_width()
        if bits == 32 and i == AT_INT32:
            return
        if bits == 64 and i == AT_INT64:
            return
        var it = IntType()
        it.bitWidth = Int8(bits)
        it.isSigned = True
        lt.INTEGER = it^
        el.converted_type = ConvertedType(
            ConvertedType.INT_8.value
            + Int32(0 if bits == 8 else (1 if bits == 16 else 2))
        )
    elif i == AT_UINT8 or i == AT_UINT16 or i == AT_UINT32 or i == AT_UINT64:
        var bits = 8 * t.fixed_width()
        var it = IntType()
        it.bitWidth = Int8(bits)
        it.isSigned = False
        lt.INTEGER = it^
        var step = 0 if bits == 8 else (
            1 if bits == 16 else (2 if bits == 32 else 3)
        )
        el.converted_type = ConvertedType(
            ConvertedType.UINT_8.value + Int32(step)
        )
    elif i == AT_UTF8 or i == AT_LARGE_UTF8:
        if t.extension == "arrow.json":
            lt.JSON = JsonType()
            el.converted_type = ConvertedType.JSON
        else:
            lt.STRING = StringType()
            el.converted_type = ConvertedType.UTF8
    elif i == AT_DECIMAL128:
        var dt = DecimalType()
        dt.scale = Int32(t.scale)
        dt.precision = Int32(t.precision)
        lt.DECIMAL = dt^
        el.converted_type = ConvertedType.DECIMAL
        el.precision = Int32(t.precision)
        el.scale = Int32(t.scale)
    elif i == AT_DATE32:
        lt.DATE = DateType()
        el.converted_type = ConvertedType.DATE
    elif i == AT_TIME32 or i == AT_TIME64:
        var tt = TimeType()
        tt.isAdjustedToUTC = False
        tt.unit = _time_unit(t.unit)
        lt.TIME = tt^
        if t.unit == TU_MILLI:
            el.converted_type = ConvertedType.TIME_MILLIS
        elif t.unit == TU_MICRO:
            el.converted_type = ConvertedType.TIME_MICROS
    elif i == AT_TIMESTAMP:
        var utc = t.tz == "UTC"
        var ts = TimestampType()
        ts.isAdjustedToUTC = utc
        ts.unit = _time_unit(t.unit)
        lt.TIMESTAMP = ts^
        if utc and t.unit == TU_MILLI:
            el.converted_type = ConvertedType.TIMESTAMP_MILLIS
        elif utc and t.unit == TU_MICRO:
            el.converted_type = ConvertedType.TIMESTAMP_MICROS
    elif i == AT_FLOAT16:
        lt.FLOAT16 = Float16Type()
    elif i == AT_FIXED_SIZE_BINARY and t.extension == "arrow.uuid":
        lt.UUID = UUIDType()
    else:
        return
    el.logicalType = lt^


struct WriteSchema(Copyable, Defaultable, Movable):
    """The writer's mirror of the Arrow field tree, plus the Parquet schema."""

    var nodes: List[WNode]
    var roots: List[Int]
    var leaves: List[WLeaf]
    var elements: List[SchemaElement]

    def __init__(out self):
        self.nodes = List[WNode]()
        self.roots = List[Int]()
        self.leaves = List[WLeaf]()
        self.elements = List[SchemaElement]()

    def __init__(out self, *, copy: Self):
        self.nodes = copy.nodes.copy()
        self.roots = copy.roots.copy()
        self.leaves = copy.leaves.copy()
        self.elements = copy.elements.copy()

    def __init__(out self, *, deinit move: Self):
        self.nodes = move.nodes^
        self.roots = move.roots^
        self.leaves = move.leaves^
        self.elements = move.elements^


def _elem(
    var name: String, rep: Int32, n_children: Int, field_id: Int32
) -> SchemaElement:
    var el = SchemaElement()
    el.name = name^
    el.repetition_type = FieldRepetitionType(rep)
    if n_children >= 0:
        el.num_children = Int32(n_children)
    if field_id >= 0:
        el.field_id = field_id
    return el^


def _build_node(
    mut s: WriteSchema,
    arena: ArrayArena,
    node: Int,
    var name: String,
    parent_def: Int,
    parent_rep: Int,
    mut path: List[String],
    int_decimals: Bool,
) raises -> Int:
    """Build the writer node for one Arrow array, appending its schema elements.
    With `int_decimals` a decimal leaf of precision up to 18 becomes an `INT32`
    or `INT64` column; anything under a Variant group is built that way.
    """
    ref a = arena.nodes[node]
    var w = WNode()
    w.name = name.copy()
    w.arrow = a.type.copy()
    w.nullable = a.nullable
    w.field_id = a.field_id
    w.def_level = parent_def + (1 if a.nullable else 0)
    w.rep_level = parent_rep
    var rep = (
        FieldRepetitionType.OPTIONAL.value if a.nullable else FieldRepetitionType.REQUIRED.value
    )
    var id = a.type.id

    if id == AT_STRUCT:
        w.kind = WN_STRUCT
        var group = _elem(name^, rep, len(a.children), a.field_id)
        var kid_int_decimals = int_decimals
        if a.type.extension == VARIANT_EXTENSION:
            # A Variant: the struct's `metadata` and `value` children — and
            # a shredded one's `typed_value` tree — go out as they are,
            # under the `VARIANT` annotation. The shredding spec puts
            # decimal4 and decimal8 in INT32 and INT64 columns.
            check_variant_for_write(arena, node)
            kid_int_decimals = True
            var vt = VariantType()
            vt.specification_version = Int8(1)
            var lt = LogicalType()
            lt.VARIANT = vt^
            group.logicalType = lt^
        s.elements.append(group^)
        var me = len(s.nodes)
        s.nodes.append(w^)
        path.append(s.elements[len(s.elements) - 1].name.copy())
        for c in a.children:
            var kid = _build_node(
                s,
                arena,
                c,
                arena.nodes[c].name.copy(),
                w_def(s, me),
                parent_rep,
                path,
                kid_int_decimals,
            )
            s.nodes[me].children.append(kid)
        _ = path.pop()
        return me

    if id == AT_LIST or id == AT_LARGE_LIST or id == AT_MAP:
        var is_map = id == AT_MAP
        w.kind = WN_MAP if is_map else WN_LIST
        var group = _elem(name.copy(), rep, 1, a.field_id)
        var lt = LogicalType()
        if is_map:
            lt.MAP = MapType()
            group.converted_type = ConvertedType.MAP
        else:
            lt.LIST = ListType()
            group.converted_type = ConvertedType.LIST
        group.logicalType = lt^
        s.elements.append(group^)
        var me = len(s.nodes)
        w.elem_def_level = w.def_level + 1
        w.elem_rep_level = parent_rep + 1
        s.nodes.append(w^)
        path.append(name.copy())
        var inner_name = String("key_value") if is_map else String("list")
        var child = arena.nodes[node].children[0]
        var n_inner = 1
        if is_map:
            n_inner = len(arena.nodes[child].children)
        s.elements.append(
            _elem(
                inner_name.copy(),
                FieldRepetitionType.REPEATED.value,
                n_inner,
                -1,
            )
        )
        path.append(inner_name^)
        var edef = s.nodes[me].elem_def_level
        var erep = s.nodes[me].elem_rep_level
        if is_map:
            # The repeated `key_value` group *is* the entries struct: its own
            # children go straight under it, so no extra level.
            var entries = child
            var kids = List[Int]()
            for c in arena.nodes[entries].children:
                kids.append(
                    _build_node(
                        s,
                        arena,
                        c,
                        arena.nodes[c].name.copy(),
                        edef,
                        erep,
                        path,
                        int_decimals,
                    )
                )
            var entry_node = WNode()
            entry_node.name = String("key_value")
            entry_node.kind = WN_STRUCT
            entry_node.arrow = arena.nodes[entries].type.copy()
            entry_node.nullable = False
            entry_node.def_level = edef
            entry_node.rep_level = erep
            entry_node.children = kids^
            s.nodes.append(entry_node^)
            s.nodes[me].children.append(len(s.nodes) - 1)
        else:
            var kid = _build_node(
                s,
                arena,
                child,
                String("element"),
                edef,
                erep,
                path,
                int_decimals,
            )
            s.nodes[me].children.append(kid)
        _ = path.pop()
        _ = path.pop()
        return me

    # A primitive leaf.
    var phys = physical_for(a.type)
    if int_decimals and id == AT_DECIMAL128:
        phys = _integer_decimal_physical(a.type)
    w.kind = WN_PRIM
    w.leaf = len(s.leaves)
    var el = _elem(name.copy(), rep, -1, a.field_id)
    el.type_ = Type(phys[0])
    if phys[1] > 0:
        el.type_length = Int32(phys[1])
    annotate(el, a.type)
    s.elements.append(el^)
    var lc = WLeaf()
    path.append(name^)
    lc.path = path.copy()
    _ = path.pop()
    lc.arrow = a.type.copy()
    lc.physical = phys[0]
    lc.type_length = phys[1]
    lc.max_def = w.def_level
    lc.max_rep = w.rep_level
    lc.field_id = a.field_id
    s.leaves.append(lc^)
    var me = len(s.nodes)
    s.nodes.append(w^)
    return me


def w_def(s: WriteSchema, node: Int) -> Int:
    return s.nodes[node].def_level


def build_write_schema(
    arena: ArrayArena, roots: List[Int], store_decimal_as_integer: Bool = False
) raises -> WriteSchema:
    """Derive the Parquet schema from the Arrow arrays that will be written.
    `store_decimal_as_integer` is `WriterOptions`' option of that name."""
    var s = WriteSchema()
    s.elements.append(
        _elem(
            String("schema"), FieldRepetitionType.REQUIRED.value, len(roots), -1
        )
    )
    var path = List[String]()
    for r in roots:
        s.roots.append(
            _build_node(
                s,
                arena,
                r,
                arena.nodes[r].name.copy(),
                0,
                0,
                path,
                store_decimal_as_integer,
            )
        )
    return s^


# ── shredding: Arrow arrays back to levels and values ──────────────────────


struct LeafBuffer(Copyable, Defaultable, Movable):
    var defs: List[UInt16]
    var reps: List[UInt16]
    var values: PhysBuffer

    def __init__(out self):
        self.defs = List[UInt16]()
        self.reps = List[UInt16]()
        self.values = PhysBuffer()

    def __init__(out self, *, copy: Self):
        self.defs = copy.defs.copy()
        self.reps = copy.reps.copy()
        self.values = copy.values.copy()

    def __init__(out self, *, deinit move: Self):
        self.defs = move.defs^
        self.reps = move.reps^
        self.values = move.values^


def _put_le(mut out: List[UInt8], v: UInt64, n: Int):
    for k in range(n):
        out.append(UInt8((v >> UInt64(8 * k)) & 0xFF))


def _read_le(buf: List[UInt8], at: Int, n: Int) -> UInt64:
    var v: UInt64 = 0
    for k in range(n):
        v |= UInt64(buf[at + k]) << UInt64(8 * k)
    return v


def _append_decimal_int(
    mut out: PhysBuffer, leaf: WLeaf, a: ArrayData, i: Int
) raises:
    """Decimal `i` of `a` as the little-endian `INT32` or `INT64` its leaf
    holds; raises if it does not fit there."""
    var u = UInt128(0)
    for k in range(16):
        u |= UInt128(a.values[i * 16 + k]) << UInt128(8 * k)
    var x = bitcast[DType.int128](u)
    var n = 4 if leaf.physical == Type.INT32.value else 8
    var lim = Int128(1) << Int128(8 * n - 1)
    if x < -lim or x >= lim:
        raise Error(
            String(
                "parquet.writer: decimal in column '",
                a.name,
                "' does not fit its precision ",
                a.type.precision,
            )
        )
    _put_le(out.bytes, UInt64(u & UInt128(0xFFFFFFFFFFFFFFFF)), n)
    out.count += 1


def append_physical(
    mut out: PhysBuffer, leaf: WLeaf, a: ArrayData, i: Int
) raises:
    """Append value `i` of `a` in the leaf's physical Parquet representation."""
    var id = a.type.id
    if id == AT_BOOL:
        out.append_bool(bit_get(Span(a.values), i))
        return
    if (
        id == AT_UTF8
        or id == AT_BINARY
        or id == AT_LARGE_UTF8
        or id == AT_LARGE_BINARY
    ):
        var lo = Int(a.offsets[i])
        var hi = Int(a.offsets[i + 1])
        out.append_bytes(Span(a.values)[lo:hi])
        return
    if id == AT_DECIMAL128:
        if (
            leaf.physical == Type.INT32.value
            or leaf.physical == Type.INT64.value
        ):
            _append_decimal_int(out, leaf, a, i)
            return
        # Arrow stores decimals little-endian; Parquet's FLBA wants big-endian.
        for k in range(16):
            out.bytes.append(a.values[i * 16 + 15 - k])
        out.count += 1
        return
    var w = a.type.fixed_width()
    if (
        leaf.physical == Type.FIXED_LEN_BYTE_ARRAY.value
        or leaf.physical == Type.FLOAT.value
        or leaf.physical == Type.DOUBLE.value
    ):
        out.bytes.extend(Span(a.values)[i * w : (i + 1) * w])
        out.count += 1
        return
    var target = 4 if leaf.physical == Type.INT32.value else 8
    var u = _read_le(a.values, i * w, w)
    var signed = not (
        id == AT_UINT8 or id == AT_UINT16 or id == AT_UINT32 or id == AT_UINT64
    )
    if signed and w < target:
        var sign_bit = UInt64(1) << UInt64(8 * w - 1)
        if (u & sign_bit) != 0:
            u |= ~((UInt64(1) << UInt64(8 * w)) - 1)
    _put_le(out.bytes, u, target)
    out.count += 1


def shred_flat(
    s: WriteSchema,
    w: Int,
    arena: ArrayArena,
    node: Int,
    r0: Int,
    r1: Int,
    mut cols: List[LeafBuffer],
) raises -> Bool:
    """Shred a whole run of rows of an unnested column in one pass per buffer.

    A top-level primitive column has one slot per row and no repetition, so
    its definition levels are a fill (with the null slots knocked back to
    zero) and its values are a copy. Returns `False` for anything that needs
    the recursive path — a nested column, or an Arrow type whose bytes are not
    the Parquet bytes.
    """
    if s.nodes[w].kind != WN_PRIM:
        return False
    var n = r1 - r0
    if n < 0:
        return False
    ref a = arena.nodes[node]
    var id = a.type.id
    if id == AT_DECIMAL128 or id == AT_LARGE_UTF8 or id == AT_LARGE_BINARY:
        return False
    var leaf_i = s.nodes[w].leaf
    var var_len = id == AT_UTF8 or id == AT_BINARY
    var aw = a.type.fixed_width()
    if var_len:
        if cols[leaf_i].values.kind != PK_VAR or len(a.offsets) < r1 + 1:
            return False
    elif id == AT_BOOL:
        if cols[leaf_i].values.kind != PK_BOOL:
            return False
    elif (
        aw == 0
        or cols[leaf_i].values.kind != PK_FIXED
        or cols[leaf_i].values.width != aw
    ):
        return False

    # ── definition levels ─────────────────────────────────────────────────
    var d = s.nodes[w].def_level
    var nullable = a.nullable and len(a.validity) > 0
    var base = len(cols[leaf_i].defs)
    cols[leaf_i].defs.resize(base + n, UInt16(d))
    var present = n
    if nullable:
        var valid = a.validity.unsafe_ptr()
        var dp = cols[leaf_i].defs.unsafe_ptr()
        present = 0
        for k in range(n):
            var at = r0 + k
            if ((valid.unsafe_load(at >> 3) >> UInt8(at & 7)) & 1) == 1:
                present += 1
            else:
                dp.unsafe_store(base + k, 0)

    # ── values ────────────────────────────────────────────────────────────
    var dp2 = cols[leaf_i].defs.unsafe_ptr()
    if var_len:
        var off = a.offsets.unsafe_ptr()
        var vbase = len(cols[leaf_i].values.bytes)
        # Size both buffers once. The run's bytes are an upper bound on what
        # its present values hold, and growing a 180 MB column by doubling
        # would have the old and the new buffer alive at once.
        cols[leaf_i].values.bytes.reserve(
            vbase + Int(off.unsafe_load(r1)) - Int(off.unsafe_load(r0))
        )
        cols[leaf_i].values.offsets.reserve(
            len(cols[leaf_i].values.offsets) + present
        )
        if present == n:
            var lo = Int(off.unsafe_load(r0))
            var hi = Int(off.unsafe_load(r1))
            cols[leaf_i].values.bytes.extend(Span(a.values)[lo:hi])
            for k in range(n):
                cols[leaf_i].values.offsets.append(
                    vbase + Int(off.unsafe_load(r0 + k + 1)) - lo
                )
        else:
            for k in range(n):
                if Int(dp2.unsafe_load(base + k)) != d:
                    continue
                var lo = Int(off.unsafe_load(r0 + k))
                var hi = Int(off.unsafe_load(r0 + k + 1))
                cols[leaf_i].values.bytes.extend(Span(a.values)[lo:hi])
                cols[leaf_i].values.offsets.append(
                    len(cols[leaf_i].values.bytes)
                )
        cols[leaf_i].values.count += present
        return True

    if id == AT_BOOL:
        var bits = a.values.unsafe_ptr()
        for k in range(n):
            if nullable and Int(dp2.unsafe_load(base + k)) != d:
                continue
            var at = r0 + k
            cols[leaf_i].values.append_bool(
                ((bits.unsafe_load(at >> 3) >> UInt8(at & 7)) & 1) == 1
            )
        return True

    var vbase = len(cols[leaf_i].values.bytes)
    if present == n:
        cols[leaf_i].values.bytes.extend(Span(a.values)[r0 * aw : r1 * aw])
        cols[leaf_i].values.count += n
        return True
    cols[leaf_i].values.bytes.resize(vbase + present * aw, 0)
    var dst = cols[leaf_i].values.bytes.unsafe_ptr().unsafe_offset(vbase)
    var src = a.values.unsafe_ptr().unsafe_offset(r0 * aw)
    var vi = 0
    if aw == 8:
        var d8 = dst.unsafe_bitcast[UInt64]()
        var s8 = src.unsafe_bitcast[UInt64]()
        for k in range(n):
            if Int(dp2.unsafe_load(base + k)) == d:
                d8.unsafe_store(vi, s8.unsafe_load[alignment=1](k))
                vi += 1
    elif aw == 4:
        var d4 = dst.unsafe_bitcast[UInt32]()
        var s4 = src.unsafe_bitcast[UInt32]()
        for k in range(n):
            if Int(dp2.unsafe_load(base + k)) == d:
                d4.unsafe_store(vi, s4.unsafe_load[alignment=1](k))
                vi += 1
    else:
        for k in range(n):
            if Int(dp2.unsafe_load(base + k)) == d:
                for b in range(aw):
                    dst.unsafe_store(vi * aw + b, src.unsafe_load(k * aw + b))
                vi += 1
    cols[leaf_i].values.count += present
    return True


def _emit_missing(
    s: WriteSchema, w: Int, def_level: Int, rep: Int, mut cols: List[LeafBuffer]
):
    """Record one absent value for every leaf under writer node `w`."""
    ref node = s.nodes[w]
    if node.kind == WN_PRIM:
        cols[node.leaf].defs.append(UInt16(def_level))
        cols[node.leaf].reps.append(UInt16(rep))
        return
    for c in node.children:
        _emit_missing(s, c, def_level, rep, cols)


def shred(
    s: WriteSchema,
    w: Int,
    arena: ArrayArena,
    node: Int,
    i: Int,
    parent_def: Int,
    rep: Int,
    mut cols: List[LeafBuffer],
) raises:
    """Write one value of one Arrow array into the leaf buffers under it."""
    ref a = arena.nodes[node]
    if a.nullable and not bit_get(Span(a.validity), i):
        _emit_missing(s, w, parent_def, rep, cols)
        return
    var d = s.nodes[w].def_level
    var kind = s.nodes[w].kind
    if kind == WN_PRIM:
        var leaf = s.nodes[w].leaf
        cols[leaf].defs.append(UInt16(d))
        cols[leaf].reps.append(UInt16(rep))
        append_physical(cols[leaf].values, s.leaves[leaf], a, i)
        return
    if kind == WN_STRUCT:
        for k in range(len(a.children)):
            shred(
                s, s.nodes[w].children[k], arena, a.children[k], i, d, rep, cols
            )
        return
    # A list or a map.
    var lo = Int(a.offsets[i])
    var hi = Int(a.offsets[i + 1])
    if lo == hi:
        _emit_missing(s, w, d, rep, cols)
        return
    var child_w = s.nodes[w].children[0]
    var child_node = a.children[0]
    var edef = s.nodes[w].elem_def_level
    var erep = s.nodes[w].elem_rep_level
    for k in range(lo, hi):
        shred(
            s,
            child_w,
            arena,
            child_node,
            k,
            edef,
            rep if k == lo else erep,
            cols,
        )


# ── statistics ─────────────────────────────────────────────────────────────


def _stat_less(
    leaf: WLeaf, a: Span[UInt8, _], b: Span[UInt8, _]
) raises -> Bool:
    """Is `a` below `b` in the sort order this column's type requires?"""
    var phys = leaf.physical
    var id = leaf.arrow.id
    if phys == Type.BOOLEAN.value:
        return a[0] < b[0]
    if phys == Type.INT32.value:
        var ua = UInt32(_read_le_span(a, 0, 4))
        var ub = UInt32(_read_le_span(b, 0, 4))
        if id == AT_UINT8 or id == AT_UINT16 or id == AT_UINT32:
            return ua < ub
        return bitcast[DType.int32](ua) < bitcast[DType.int32](ub)
    if phys == Type.INT64.value:
        var ua = _read_le_span(a, 0, 8)
        var ub = _read_le_span(b, 0, 8)
        if id == AT_UINT64:
            return ua < ub
        return bitcast[DType.int64](ua) < bitcast[DType.int64](ub)
    if phys == Type.FLOAT.value:
        return bitcast[DType.float32](UInt32(_read_le_span(a, 0, 4))) < bitcast[
            DType.float32
        ](UInt32(_read_le_span(b, 0, 4)))
    if phys == Type.DOUBLE.value:
        return bitcast[DType.float64](_read_le_span(a, 0, 8)) < bitcast[
            DType.float64
        ](_read_le_span(b, 0, 8))
    if id == AT_DECIMAL128:
        # Big-endian two's complement: the sign bit decides first.
        var na = (a[0] & 0x80) != 0
        var nb = (b[0] & 0x80) != 0
        if na != nb:
            return na
        return compare_bytes(a, b) < 0
    return compare_bytes(a, b) < 0


def _read_le_span(s: Span[UInt8, _], at: Int, n: Int) -> UInt64:
    var v: UInt64 = 0
    for k in range(n):
        v |= UInt64(s[at + k]) << UInt64(8 * k)
    return v


def _is_nan(leaf: WLeaf, v: Span[UInt8, _]) -> Bool:
    if leaf.physical == Type.FLOAT.value:
        var f = bitcast[DType.float32](UInt32(_read_le_span(v, 0, 4)))
        return f != f
    if leaf.physical == Type.DOUBLE.value:
        var d = bitcast[DType.float64](_read_le_span(v, 0, 8))
        return d != d
    return False


@always_inline
def _var_less(values: PhysBuffer, i: Int, j: Int) -> Bool:
    """Is byte-array value `i` below value `j`, unsigned lexicographically?"""
    var off = values.offsets.unsafe_ptr()
    var bp = values.bytes.unsafe_ptr()
    var ai = Int(off.unsafe_load(i))
    var na = Int(off.unsafe_load(i + 1)) - ai
    var bi = Int(off.unsafe_load(j))
    var nb = Int(off.unsafe_load(j + 1)) - bi
    var n = na if na < nb else nb
    for k in range(n):
        var x = bp.unsafe_load(ai + k)
        var y = bp.unsafe_load(bi + k)
        if x != y:
            return x < y
    return na < nb


comptime MM_GENERIC = 0
"""This type needs the generic byte comparator."""
comptime MM_BOUNDS = 1
"""Bounds found and written."""
comptime MM_NONE = 2
"""Handled, but there is nothing to report: every value was NaN."""


@always_inline
def _scan_bounds[
    dt: DType
](values: PhysBuffer, first: Int, stop: Int) -> Tuple[Scalar[dt], Scalar[dt]]:
    """The smallest and largest of `values[first:stop]`, read as `dt`.

    No index, and no branch: the bound *is* the answer the caller wants, so
    the loop carries two values and a compare-and-select each rather than a
    value, an index and a branch that the float paths cannot fold away. NaN
    fails both comparisons, so a NaN can never displace a bound as long as the
    seed is not one — which is the caller's job.

    Among values that compare equal the earliest wins, and for floats that is
    load-bearing: `-0.0` and `+0.0` are equal, so which one a bound reports is
    decided by which came first. The lane-wise pass cannot honour that on its
    own, so `_first_zero` puts it back.
    """
    comptime W = 32 // size_of[Scalar[dt]]()
    var p = values.bytes.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()
    var seed = p.unsafe_load[alignment=1](first)
    var mn = seed
    var mx = seed
    var i = first
    if stop - first >= W:
        var vmn = SIMD[dt, W](seed)
        var vmx = vmn
        while i + W <= stop:
            var v = p.unsafe_load[width=W, alignment=1](i)
            vmn = v.lt(vmn).select(v, vmn)
            vmx = v.gt(vmx).select(v, vmx)
            i += W
        mn = vmn.reduce_min()
        mx = vmx.reduce_max()
    while i < stop:
        var v = p.unsafe_load[alignment=1](i)
        if v < mn:
            mn = v
        if v > mx:
            mx = v
        i += 1
    return (mn, mx)


@always_inline
def _first_zero[
    dt: DType
](values: PhysBuffer, first: Int, stop: Int) -> Scalar[dt]:
    """The first of these floats that equals zero, `-0.0` and `+0.0` alike.

    A bound of zero is reported with the sign of the *first* zero in the
    chunk, which is what a scalar scan that only replaces a bound on a strict
    improvement produces. Parquet suggests writers should prefer `-0.0` for a
    minimum and `+0.0` for a maximum; this writer does not do that, and this
    is not the change that should start.
    """
    var p = values.bytes.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()
    for i in range(first, stop):
        var v = p.unsafe_load[alignment=1](i)
        if v == 0:
            return v
    return 0


@always_inline
def _append_le(mut out: List[UInt8], bits: UInt64, width: Int):
    """One statistic, little-endian — the layout PLAIN uses for these types."""
    for b in range(width):
        out.append(UInt8((bits >> UInt64(8 * b)) & 0xFF))


@always_inline
def _float_bounds[
    dt: DType, bits: DType
](
    values: PhysBuffer,
    start: Int,
    count: Int,
    mut mn: List[UInt8],
    mut mx: List[UInt8],
) -> Int:
    """`FLOAT` / `DOUBLE` bounds: NaN is never one, and all-NaN has none."""
    var p = values.bytes.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()
    var stop = start + count
    var first = start
    while first < stop:
        var v = p.unsafe_load[alignment=1](first)
        if v == v:
            break
        first += 1
    if first == stop:
        return MM_NONE
    var got = _scan_bounds[dt](values, first, stop)
    var lo = got[0]
    var hi = got[1]
    if lo == 0:
        lo = _first_zero[dt](values, first, stop)
    if hi == 0:
        hi = _first_zero[dt](values, first, stop)
    comptime width = size_of[Scalar[dt]]()
    _append_le(mn, UInt64(bitcast[bits](lo)), width)
    _append_le(mx, UInt64(bitcast[bits](hi)), width)
    return MM_BOUNDS


def _min_max_numeric(
    leaf: WLeaf,
    values: PhysBuffer,
    start: Int,
    count: Int,
    mut mn: List[UInt8],
    mut mx: List[UInt8],
) raises -> Int:
    """The bounds of `count` values, for the physical types that fit in a
    register, appended to `mn` and `mx`. `MM_GENERIC` for the types that need
    the generic comparator.
    """
    var phys = leaf.physical
    var id = leaf.arrow.id
    if values.kind == PK_VAR and id != AT_DECIMAL128:
        # BYTE_ARRAY sorts unsigned lexicographically, and no byte array is a
        # NaN, so the whole scan is one comparison per value. The bound here
        # is a run of bytes rather than a register, so this path does keep an
        # index.
        var lo = start
        var hi = start
        for i in range(start + 1, start + count):
            if _var_less(values, i, lo):
                lo = i
            elif _var_less(values, hi, i):
                hi = i
        mn.extend(values.value_span(lo))
        mx.extend(values.value_span(hi))
        return MM_BOUNDS
    if phys == Type.INT64.value and values.width == 8:
        if id == AT_UINT64:
            var got = _scan_bounds[DType.uint64](values, start, start + count)
            _append_le(mn, got[0], 8)
            _append_le(mx, got[1], 8)
        else:
            var got = _scan_bounds[DType.int64](values, start, start + count)
            _append_le(mn, bitcast[DType.uint64](got[0]), 8)
            _append_le(mx, bitcast[DType.uint64](got[1]), 8)
        return MM_BOUNDS
    if phys == Type.INT32.value and values.width == 4:
        if id == AT_UINT8 or id == AT_UINT16 or id == AT_UINT32:
            var got = _scan_bounds[DType.uint32](values, start, start + count)
            _append_le(mn, UInt64(got[0]), 4)
            _append_le(mx, UInt64(got[1]), 4)
        else:
            var got = _scan_bounds[DType.int32](values, start, start + count)
            _append_le(mn, UInt64(bitcast[DType.uint32](got[0])), 4)
            _append_le(mx, UInt64(bitcast[DType.uint32](got[1])), 4)
        return MM_BOUNDS
    if phys == Type.DOUBLE.value and values.width == 8:
        return _float_bounds[DType.float64, DType.uint64](
            values, start, count, mn, mx
        )
    if phys == Type.FLOAT.value and values.width == 4:
        return _float_bounds[DType.float32, DType.uint32](
            values, start, count, mn, mx
        )
    return MM_GENERIC


def min_max(
    leaf: WLeaf, values: PhysBuffer, start: Int, count: Int
) raises -> Tuple[List[UInt8], List[UInt8], Bool]:
    """The bounds of `count` values from `start`, in this column's sort order.
    """
    var mn = List[UInt8]()
    var mx = List[UInt8]()
    if count == 0:
        return (mn^, mx^, False)
    if values.kind == PK_BOOL:
        var seen_false = False
        var seen_true = False
        for k in range(count):
            if values.bool_at(start + k):
                seen_true = True
            else:
                seen_false = True
        mn.append(UInt8(0) if seen_false else UInt8(1))
        mx.append(UInt8(1) if seen_true else UInt8(0))
        return (mn^, mx^, True)
    var fast = _min_max_numeric(leaf, values, start, count, mn, mx)
    if fast != MM_GENERIC:
        return (mn^, mx^, fast == MM_BOUNDS)
    var lo = -1
    var hi = -1
    for k in range(count):
        var i = start + k
        var v = values.value_span(i)
        if _is_nan(leaf, v):
            continue
        if lo < 0:
            lo = i
            hi = i
            continue
        if _stat_less(leaf, v, values.value_span(lo)):
            lo = i
        if _stat_less(leaf, values.value_span(hi), v):
            hi = i
    if lo < 0:
        return (mn^, mx^, False)
    mn.extend(values.value_span(lo))
    mx.extend(values.value_span(hi))
    return (mn^, mx^, True)


def column_statistics(
    leaf: WLeaf, buf: LeafBuffer, null_count: Int
) raises -> Statistics:
    var st = Statistics()
    st.null_count = Int64(null_count)
    var got = min_max(leaf, buf.values, 0, buf.values.count)
    if got[2]:
        st.min_value = got[0].copy()
        st.max_value = got[1].copy()
        st.is_min_value_exact = True
        st.is_max_value_exact = True
    return st^


# ── dictionaries ───────────────────────────────────────────────────────────

comptime DICT_MAX_VALUES = 8192
"""How many distinct values a column chunk's dictionary may hold.

Past this the build is abandoned and the chunk is written `PLAIN`, so this is
both the size rule and the ceiling on the work a chunk that will never be
dictionary-encoded can cost: `DICT_MAX_VALUES` inserts, not one per value.

8192 is where a dictionary stops paying on compressible data. Writing 65,536
values with SNAPPY, dictionary against `PLAIN`, on values drawn cyclically from
a pool of that size:

| distinct | `INT64` | `DOUBLE` | `BYTE_ARRAY` |
| --- | --- | --- | --- |
| 512 | 0.23× | 0.23× | 0.14× |
| 2048 | 0.47× | 0.47× | 0.29× |
| 8192 | 0.74× | 0.74× | 0.53× |
| 16384 | 1.02× | 1.02× | 0.79× |
| 32768 | 1.28× | 1.31× | 1.10× |

At 32768 — which is what a cap of `n_values / 2` allows — the dictionary makes
the fixed-width chunks 30% *bigger*. On values that do not compress the
dictionary keeps winning further out (0.82× at 32768 distinct `INT64`), so a
chunk with 8k–32k distinct incompressible values is the case this cap gives up
on; a mid-chunk fallback that kept what it had already encoded, the way
parquet-cpp does, would not have to choose.

The dictionary indices are `UInt16`, so the cap can never exceed 65535.
"""


@always_inline
def dict_value_cap(n_values: Int) -> Int:
    """The largest dictionary index `n_values` values may produce, or abandon.

    Half the chunk is the older, weaker bound and still applies to a short
    chunk, where 8192 distinct values are not reachable anyway; the floor of 64
    keeps a tiny chunk — which cannot pay for a dictionary page either way —
    from abandoning on its second value.
    """
    var cap = DICT_MAX_VALUES
    if n_values // 2 < cap:
        cap = n_values // 2
    if cap < 64:
        cap = 64
    return cap


@always_inline
def _hash_bytes(v: Span[UInt8, _]) -> UInt64:
    var h: UInt64 = 0xCBF29CE484222325
    for b in v:
        h = (h ^ UInt64(b)) * 0x100000001B3
    return h


@always_inline
def _mix(h: UInt64) -> UInt64:
    """A finaliser, so the low bits of a hash are usable as a bucket index."""
    var x = h
    x ^= x >> 33
    x *= 0xFF51AFD7ED558CCD
    x ^= x >> 33
    return x


struct DictBuilder(Defaultable, Movable):
    """Distinct values in first-seen order, with an open-addressed index.

    The index is a flat power-of-two table of `Int32` dictionary indices with
    linear probing — one array, no per-bucket allocation, no `Dict` and no
    `List` of collisions.

    A 4- or 8-byte fixed-width column sets `key_width` and is indexed by the
    integer value itself: the hash is a multiply-shift of the key and the
    comparison is an integer compare, so a value costs no span construction
    and no byte loop at all. Everything else hashes and compares bytes.
    """

    var values: PhysBuffer
    var slots: List[Int32]
    var mask: UInt64
    var used: Int
    var key_width: Int
    """4 or 8 for the integer-keyed mode, 0 for the byte-keyed one."""

    def __init__(out self):
        self = Self(PK_FIXED, 0, 0)

    def __init__(out self, kind: Int, width: Int, expect: Int = 0):
        self.values = PhysBuffer(kind, width)
        var cap = 1024
        while cap < expect * 2 and cap < (1 << 20):
            cap <<= 1
        self.slots = List[Int32](length=cap, fill=-1)
        self.mask = UInt64(cap - 1)
        self.used = 0
        self.key_width = (
            width if kind == PK_FIXED and (width == 4 or width == 8) else 0
        )

    def __init__(out self, *, deinit move: Self):
        self.values = move.values^
        self.slots = move.slots^
        self.mask = move.mask
        self.used = move.used
        self.key_width = move.key_width

    @always_inline
    def _stored_key(self, at: Int) -> UInt64:
        var p = self.values.bytes.unsafe_ptr().unsafe_offset(
            at * self.key_width
        )
        if self.key_width == 8:
            return p.unsafe_bitcast[UInt64]().unsafe_load[alignment=1](0)
        return UInt64(p.unsafe_bitcast[UInt32]().unsafe_load[alignment=1](0))

    def _grow(mut self) raises:
        var cap = (Int(self.mask) + 1) * 2
        var fresh = List[Int32](length=cap, fill=-1)
        var mask = UInt64(cap - 1)
        var dst = fresh.unsafe_ptr()
        for k in range(self.values.count):
            var h: UInt64
            if self.key_width:
                h = _mix(self._stored_key(k)) & mask
            else:
                h = _mix(_hash_bytes(self.values.value_span(k))) & mask
            while dst.unsafe_load(Int(h)) >= 0:
                h = (h + 1) & mask
            dst.unsafe_store(Int(h), Int32(k))
        self.slots = fresh^
        self.mask = mask

    def index_of_key(mut self, key: UInt64) raises -> Int:
        """The dictionary index of an integer-keyed value, adding it if new."""
        var h = _mix(key) & self.mask
        var table = self.slots.unsafe_ptr()
        while True:
            var at = Int(table.unsafe_load(Int(h)))
            if at < 0:
                break
            if self._stored_key(at) == key:
                return at
            h = (h + 1) & self.mask
        var idx = self.values.count
        for b in range(self.key_width):
            self.values.bytes.append(UInt8((key >> UInt64(8 * b)) & 0xFF))
        self.values.count += 1
        self.slots[Int(h)] = Int32(idx)
        self.used += 1
        if self.used * 4 > (Int(self.mask) + 1) * 3:
            self._grow()
        return idx

    def index_of(mut self, v: Span[UInt8, _]) raises -> Int:
        var vp = v.unsafe_ptr()
        var nv = len(v)
        var raw: UInt64 = 0xCBF29CE484222325
        for k in range(nv):
            raw = (raw ^ UInt64(vp.unsafe_load(k))) * 0x100000001B3
        var h = _mix(raw) & self.mask
        var table = self.slots.unsafe_ptr()
        while True:
            var at = Int(table.unsafe_load(Int(h)))
            if at < 0:
                break
            var e = self.values.value_span(at)
            if len(e) == nv:
                var ep = e.unsafe_ptr()
                var same = True
                for k in range(nv):
                    if ep.unsafe_load(k) != vp.unsafe_load(k):
                        same = False
                        break
                if same:
                    return at
            h = (h + 1) & self.mask
        var idx = self.values.count
        if self.values.kind == PK_VAR:
            self.values.append_bytes(v)
        else:
            self.values.bytes.extend(v)
            self.values.count += 1
        self.slots[Int(h)] = Int32(idx)
        self.used += 1
        if self.used * 4 > (Int(self.mask) + 1) * 3:
            self._grow()
        return idx


# ── where the bytes go ─────────────────────────────────────────────────────


trait ByteSink:
    """Somewhere a `ParquetWriter` can hand finished bytes to, in file order.

    The writer never seeks: every call appends to what the previous call
    wrote, so a file, a socket, a multipart upload or a `List` all fit.
    """

    def write_bytes(mut self, data: Span[UInt8, _]) raises:
        """Append `data` to the output."""
        ...


struct ListSink(ByteSink, Defaultable, Movable):
    """Collects the output in memory. What `ParquetWriter.finish` uses."""

    var bytes: List[UInt8]

    def __init__(out self):
        self.bytes = List[UInt8]()

    def __init__(out self, *, deinit move: Self):
        self.bytes = move.bytes^

    def write_bytes(mut self, data: Span[UInt8, _]) raises:
        self.bytes.extend(data)


struct FileSink(ByteSink, Movable):
    """Writes the output to a local file as it is produced."""

    # Empty once `close` has run: closing a `FileHandle` consumes it.
    var handle: Optional[FileHandle]

    def __init__(out self, path: StringSpan) raises:
        self.handle = open(String(path), "w")

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle^

    def write_bytes(mut self, data: Span[UInt8, _]) raises:
        if not self.handle:
            raise Error("FileSink: write after close")
        self.handle.value().write_bytes(data)

    def close(mut self) raises:
        if self.handle:
            self.handle.take().close()


struct WrittenFile(Movable):
    """What `ParquetWriter.finish_to` wrote: the footer and the file's size.

    `metadata` is the `FileMetaData` the footer was serialised from — row
    counts, every column chunk's sizes, value counts, statistics and page
    offsets — so a caller that needs them (an Iceberg `data_file`, say) can
    take them from here rather than parsing the bytes it just wrote.
    """

    var metadata: FileMetaData
    var file_size: Int

    def __init__(out self, var metadata: FileMetaData, file_size: Int):
        self.metadata = metadata^
        self.file_size = file_size

    def __init__(out self, *, deinit move: Self):
        self.metadata = move.metadata^
        self.file_size = move.file_size


# ── encoding a row group: plan, pages, assembly ────────────────────────────
#
# A column chunk is encoded in three steps, and the split is what lets the
# work run on several threads without changing a byte of the output:
#
#   1. *plan* (`_plan_chunk`, one per leaf): build the dictionary or give up on
#      it, and decide where every data page starts and ends. Everything that
#      depends on what came before in the chunk is decided here.
#   2. *pages* (`_encode_page`, one per page, and one for the dictionary): the
#      levels and values of one page, compressed, behind their header, plus
#      that page's bounds. A page reads only its own slice of the leaf and the
#      plan, so pages are independent of each other and of other leaves.
#   3. *assembly* (`ParquetWriter._assemble_chunk`, serial, in file order): lay
#      the pages end to end, give each its offset, and fold the page bounds
#      into the chunk's statistics in page order.
#
# With `num_workers = 1` the first two steps are plain loops on the calling
# thread; with more, each is one `parallel_for` over the same task list. The
# functions are the same and so are their inputs, and assembly does not
# depend on which worker finished first — which is the whole argument for the
# threaded output being byte-identical to the serial one, and
# `test_parallel_write_is_byte_identical` checks it.


struct _PagePlan(Copyable, Defaultable, Movable):
    """One data page: which slots, which values, and its first row."""

    var s0: Int
    var s1: Int
    var v0: Int
    """The first value (not slot) of the page."""
    var nv: Int
    """How many values (non-null slots at the leaf's max definition level)."""
    var first_row: Int64

    def __init__(out self):
        self.s0 = 0
        self.s1 = 0
        self.v0 = 0
        self.nv = 0
        self.first_row = 0

    def __init__(out self, *, copy: Self):
        self.s0 = copy.s0
        self.s1 = copy.s1
        self.v0 = copy.v0
        self.nv = copy.nv
        self.first_row = copy.first_row

    def __init__(out self, *, deinit move: Self):
        self.s0 = move.s0
        self.s1 = move.s1
        self.v0 = move.v0
        self.nv = move.nv
        self.first_row = move.first_row


struct _ChunkPlan(Defaultable, Movable):
    """Step 1's answer for one leaf."""

    var use_dict: Bool
    var indices: List[UInt16]
    var dict: PhysBuffer
    var pages: List[_PagePlan]
    var bloom: List[UInt8]
    """The chunk's serialised bloom filter, or nothing."""

    def __init__(out self):
        self.use_dict = False
        self.indices = List[UInt16]()
        self.dict = PhysBuffer()
        self.pages = List[_PagePlan]()
        self.bloom = List[UInt8]()

    def __init__(out self, *, deinit move: Self):
        self.use_dict = move.use_dict
        self.indices = move.indices^
        self.dict = move.dict^
        self.pages = move.pages^
        self.bloom = move.bloom^


struct _EncodedPage(Defaultable, Movable):
    """Step 2's answer for one page: its header and its compressed body,
    kept apart so that neither is copied before it reaches the sink."""

    var header: List[UInt8]
    var body: List[UInt8]
    var uncompressed: Int
    """The body's size before compression, header excluded."""
    var lo: List[UInt8]
    var hi: List[UInt8]
    var has_bounds: Bool

    def __init__(out self):
        self.header = List[UInt8]()
        self.body = List[UInt8]()
        self.uncompressed = 0
        self.lo = List[UInt8]()
        self.hi = List[UInt8]()
        self.has_bounds = False

    def __init__(out self, *, deinit move: Self):
        self.header = move.header^
        self.body = move.body^
        self.uncompressed = move.uncompressed
        self.lo = move.lo^
        self.hi = move.hi^
        self.has_bounds = move.has_bounds

    def size(self) -> Int:
        """Header and body: the page's `compressed_page_size` in an index."""
        return len(self.header) + len(self.body)

    def set(mut self, var header: PageHeader, var body: List[UInt8]) raises:
        var w = TCompactProtocolWriter()
        header.write(w)
        self.header = w^.take()
        # A codec sizes its output for the worst case and gives back a list
        # that still owns all of it — zstd.mojo zero-fills `ZSTD_compressBound`
        # bytes, so the slack is resident, not just reserved. A row group's
        # pages all wait for assembly, so keeping that slack would hold about
        # the uncompressed size of the row group again; keep the bytes only.
        if body.capacity() > len(body) + len(body) // 8 + 4096:
            var tight = List[UInt8](capacity=len(body))
            tight.extend(Span(body))
            self.body = tight^
        else:
            self.body = body^


@always_inline
def _present(leaf: WLeaf, buf: LeafBuffer, slot: Int) -> Bool:
    """Does `slot` carry a value, rather than a null or an empty list?"""
    return leaf.max_def == 0 or Int(buf.defs[slot]) == leaf.max_def


def _plan_chunk(
    leaf: WLeaf, buf: LeafBuffer, options: WriterOptions
) raises -> _ChunkPlan:
    """Step 1: the dictionary, if it pays for itself, and the page breaks."""
    var plan = _ChunkPlan()
    var n_slots = len(buf.defs)
    var n_values = buf.values.count

    # Dictionary, if it pays for itself. The build stops at
    # `dict_value_cap` distinct values — the point where a dictionary is no
    # longer smaller than PLAIN — rather than indexing half the chunk and
    # throwing the answer away.
    var use_dict = (
        options.use_dictionary and buf.values.kind != PK_BOOL and n_values > 0
    )
    if use_dict:
        var cap = dict_value_cap(n_values)
        var builder = DictBuilder(buf.values.kind, buf.values.width, cap)
        plan.indices.resize(n_values, 0)
        var out_idx = plan.indices.unsafe_ptr()
        var kw = builder.key_width
        var src = buf.values.bytes.unsafe_ptr()
        for i in range(n_values):
            var k: Int
            if kw == 8:
                k = builder.index_of_key(
                    src.unsafe_offset(i * 8)
                    .unsafe_bitcast[UInt64]()
                    .unsafe_load[alignment=1](0)
                )
            elif kw == 4:
                k = builder.index_of_key(
                    UInt64(
                        src.unsafe_offset(i * 4)
                        .unsafe_bitcast[UInt32]()
                        .unsafe_load[alignment=1](0)
                    )
                )
            else:
                k = builder.index_of(buf.values.value_span(i))
            if k > cap:
                use_dict = False
                break
            out_idx.unsafe_store(i, UInt16(k))
        if use_dict:
            swap(plan.dict, builder.values)
        else:
            plan.indices = List[UInt16]()
    plan.use_dict = use_dict

    # Data pages, split at record boundaries by target page size. A flat
    # column has one slot per record, so its record starts are the slot
    # numbers and the list never has to be built.
    #
    # A slot is costed at the type's width (8 when it has none), except in a
    # `BYTE_ARRAY` chunk written `PLAIN`, where it is costed at what PLAIN
    # actually writes for it: four length bytes and the value. Without that,
    # a column of 3 KB strings was costed at 8 bytes a value and came out as
    # one page of the whole chunk — 180 MB in one page for a JSON column —
    # which no reader can skip into and no writer can compress in parallel.
    var flat = leaf.max_rep == 0
    var starts = List[Int]()
    var n_records = n_slots
    if not flat:
        for i in range(n_slots):
            if buf.reps[i] == 0:
                starts.append(i)
        starts.append(n_slots)
        n_records = len(starts) - 1
    var value_width = leaf.type_length if leaf.type_length > 0 else 8
    var by_bytes = buf.values.kind == PK_VAR and not use_dict
    var off = buf.values.offsets.unsafe_ptr()
    var rec = 0
    var first_row: Int64 = 0
    var value_cursor = 0
    var cost_cursor = 0
    # `cost_cursor` is the next value the `by_bytes` costing has not counted.
    while rec < n_records:
        var rec_end = rec
        var bytes_so_far = 0
        while rec_end < n_records:
            var a = rec_end if flat else starts[rec_end]
            var b = rec_end + 1 if flat else starts[rec_end + 1]
            if by_bytes:
                for s in range(a, b):
                    if _present(leaf, buf, s):
                        bytes_so_far += (
                            4
                            + Int(off.unsafe_load(cost_cursor + 1))
                            - Int(off.unsafe_load(cost_cursor))
                        )
                        cost_cursor += 1
            else:
                bytes_so_far += (b - a) * value_width
            rec_end += 1
            if bytes_so_far >= options.data_page_size:
                break
        var p = _PagePlan()
        p.s0 = rec if flat else starts[rec]
        p.s1 = rec_end if flat else starts[rec_end]
        p.v0 = value_cursor
        p.nv = p.s1 - p.s0
        if leaf.max_def > 0:
            p.nv = 0
            var dp = buf.defs.unsafe_ptr()
            for i in range(p.s0, p.s1):
                if Int(dp.unsafe_load(i)) == leaf.max_def:
                    p.nv += 1
        p.first_row = first_row
        value_cursor += p.nv
        first_row += Int64(rec_end - rec)
        rec = rec_end
        plan.pages.append(p^)
    return plan^


def _encode_bloom(
    buf: LeafBuffer, plan: _ChunkPlan, wanted: BloomFilterOptions
) raises -> List[UInt8]:
    """The bloom filter of one chunk, header included; nothing for a chunk
    with no values."""
    if buf.values.count == 0:
        return List[UInt8]()
    var n = plan.dict.count if plan.use_dict else buf.values.count
    var filter = BloomFilter.sized(
        bloom_filter_bytes(
            wanted.ndv if wanted.ndv > 0 else n, wanted.fpp, wanted.max_bytes
        )
    )
    if plan.use_dict:
        filter.insert_all(plan.dict)
    else:
        filter.insert_all(buf.values)
    if wanted.ndv == 0:
        filter.shrink(wanted.fpp)
    return filter.serialize()


def _encode_dict_page[
    Codecs: CodecSet
](leaf: WLeaf, plan: _ChunkPlan, options: WriterOptions) raises -> _EncodedPage:
    """Step 2 for the dictionary page."""
    var out = _EncodedPage()
    var body = _plain_bytes(leaf, plan.dict)
    var compressed = Codecs.compress_level(
        options.codec, Span(body), options.compression_level
    )
    var ph = PageHeader()
    ph.type_ = PageType.DICTIONARY_PAGE
    ph.uncompressed_page_size = Int32(len(body))
    ph.compressed_page_size = Int32(len(compressed))
    var dh = DictionaryPageHeader()
    dh.num_values = Int32(plan.dict.count)
    dh.encoding = Encoding.PLAIN
    ph.dictionary_page_header = dh^
    out.set(ph^, compressed^)
    out.uncompressed = len(body)
    return out^


def _encode_page[
    Codecs: CodecSet
](
    leaf: WLeaf,
    buf: LeafBuffer,
    plan: _ChunkPlan,
    page: Int,
    options: WriterOptions,
) raises -> _EncodedPage:
    """Step 2 for one data page: levels, values, compression, bounds."""
    ref p = plan.pages[page]
    var out = _EncodedPage()
    var body = List[UInt8]()
    if leaf.max_rep > 0:
        body.extend(
            Span(
                encode_levels(
                    Span(buf.reps)[p.s0 : p.s1], _bit_width(leaf.max_rep)
                )
            )
        )
    if leaf.max_def > 0:
        body.extend(
            Span(
                encode_levels(
                    Span(buf.defs)[p.s0 : p.s1], _bit_width(leaf.max_def)
                )
            )
        )
    if plan.use_dict:
        var width = _bit_width(plan.dict.count - 1)
        body.append(UInt8(width))
        body.extend(
            Span(encode_hybrid(Span(plan.indices)[p.v0 : p.v0 + p.nv], width))
        )
    else:
        _plain_into(body, leaf, buf.values, p.v0, p.nv)
    var compressed = Codecs.compress_level(
        options.codec, Span(body), options.compression_level
    )
    var ph = PageHeader()
    ph.type_ = PageType.DATA_PAGE
    ph.uncompressed_page_size = Int32(len(body))
    ph.compressed_page_size = Int32(len(compressed))
    var dph = DataPageHeader()
    dph.num_values = Int32(p.s1 - p.s0)
    dph.encoding = Encoding(
        Encoding.RLE_DICTIONARY.value if plan.use_dict else Encoding.PLAIN.value
    )
    dph.definition_level_encoding = Encoding.RLE
    dph.repetition_level_encoding = Encoding.RLE
    ph.data_page_header = dph^
    out.set(ph^, compressed^)
    out.uncompressed = len(body)
    if options.write_statistics or options.write_page_index:
        var bounds = min_max(leaf, buf.values, p.v0, p.nv)
        out.lo = bounds[0].copy()
        out.hi = bounds[1].copy()
        out.has_bounds = bounds[2]
    return out^


struct _EncodeCtx(Movable):
    """Everything steps 1 and 2 of one row group read, and where they write.

    Task `k` of step 1 writes `plans[k]`; task `k` of step 2 writes
    `pages[k]`. No two tasks share an output slot, and what they read — the
    leaves, the shredded buffers, the plans once step 1 has joined — is not
    written while they run. A task cannot raise across a thread, so a failure
    lands in its own error cell and is re-raised in task order after the
    join, which makes the error a bad batch gives independent of the worker
    count.
    """

    var leaves: List[WLeaf]
    var bufs: List[LeafBuffer]
    var options: WriterOptions
    var bloom_of_leaf: List[Int]
    """Each leaf's index in `options.bloom_filters`, or -1."""
    var plans: List[_ChunkPlan]
    var plan_errors: List[String]
    var task_leaf: List[Int]
    var task_page: List[Int]
    """`-1` for a leaf's dictionary page."""
    var leaf_first_task: List[Int]
    """Where each leaf's pages start in the step 2 lists; one past the end at
    `len(leaves)`."""
    var pages: List[_EncodedPage]
    var page_errors: List[String]

    def __init__(
        out self,
        var leaves: List[WLeaf],
        var bufs: List[LeafBuffer],
        var options: WriterOptions,
        var bloom_of_leaf: List[Int],
    ):
        var n = len(leaves)
        self.leaves = leaves^
        self.bufs = bufs^
        self.options = options^
        self.bloom_of_leaf = bloom_of_leaf^
        self.plans = List[_ChunkPlan]()
        for _ in range(n):
            self.plans.append(_ChunkPlan())
        self.plan_errors = List[String](length=n, fill=String())
        self.task_leaf = List[Int]()
        self.task_page = List[Int]()
        self.leaf_first_task = List[Int]()
        self.pages = List[_EncodedPage]()
        self.page_errors = List[String]()

    def __init__(out self, *, deinit move: Self):
        self.leaves = move.leaves^
        self.bufs = move.bufs^
        self.options = move.options^
        self.bloom_of_leaf = move.bloom_of_leaf^
        self.plans = move.plans^
        self.plan_errors = move.plan_errors^
        self.task_leaf = move.task_leaf^
        self.task_page = move.task_page^
        self.leaf_first_task = move.leaf_first_task^
        self.pages = move.pages^
        self.page_errors = move.page_errors^

    def queue_pages(mut self):
        """Lay out step 2's tasks from step 1's plans: leaf-major, each
        leaf's dictionary first and then its pages, which is file order."""
        for i in range(len(self.leaves)):
            self.leaf_first_task.append(len(self.task_leaf))
            if self.plans[i].use_dict:
                self.task_leaf.append(i)
                self.task_page.append(-1)
            for p in range(len(self.plans[i].pages)):
                self.task_leaf.append(i)
                self.task_page.append(p)
        self.leaf_first_task.append(len(self.task_leaf))
        var n = len(self.task_leaf)
        for _ in range(n):
            self.pages.append(_EncodedPage())
        self.page_errors = List[String](length=n, fill=String())


def _plan_task(k: Int, mut ctx: _EncodeCtx) -> None:
    try:
        ctx.plans[k] = _plan_chunk(ctx.leaves[k], ctx.bufs[k], ctx.options)
        var b = ctx.bloom_of_leaf[k]
        if b >= 0:
            ctx.plans[k].bloom = _encode_bloom(
                ctx.bufs[k], ctx.plans[k], ctx.options.bloom_filters[b]
            )
    except e:
        ctx.plan_errors[k] = String(e)


def _page_task[Codecs: CodecSet](k: Int, mut ctx: _EncodeCtx) -> None:
    var leaf = ctx.task_leaf[k]
    var page = ctx.task_page[k]
    try:
        if page < 0:
            ctx.pages[k] = _encode_dict_page[Codecs](
                ctx.leaves[leaf], ctx.plans[leaf], ctx.options
            )
        else:
            ctx.pages[k] = _encode_page[Codecs](
                ctx.leaves[leaf],
                ctx.bufs[leaf],
                ctx.plans[leaf],
                page,
                ctx.options,
            )
    except e:
        ctx.page_errors[k] = String(e)


def _first_error(errors: List[String]) raises:
    for k in range(len(errors)):
        if errors[k]:
            raise Error(errors[k])


def _bloom_leaves(
    leaves: List[WLeaf], wanted: List[BloomFilterOptions]
) raises -> List[Int]:
    """For each leaf, which of `wanted` names it, or -1."""
    var out = List[Int](length=len(leaves), fill=-1)
    for w in range(len(wanted)):
        wanted[w].check()
        var found = False
        for k in range(len(leaves)):
            if String(".").join(leaves[k].path) != wanted[w].column:
                continue
            if leaves[k].physical == Type.BOOLEAN.value:
                raise Error(
                    String(
                        "parquet.writer: '",
                        wanted[w].column,
                        "' is BOOLEAN, which has no bloom filters",
                    )
                )
            out[k] = w
            found = True
        if not found:
            raise Error(
                String(
                    "parquet.writer: no leaf column '",
                    wanted[w].column,
                    "' to write a bloom filter for",
                )
            )
    return out^


# ── the writer ─────────────────────────────────────────────────────────────


struct ParquetWriter[Codecs: CodecSet = DefaultCodecs](Movable):
    """Writes Arrow arrays out as Parquet. One `write_batch` per record batch.

    Finished row groups wait in the writer until they are handed to a
    `ByteSink`: `flush_to` hands over what is ready, `write_batch_to` does it
    after every row group, and `finish_to` writes the rest and the footer.
    `finish` is the in-memory spelling of the same thing. A writer that is
    flushed as it goes holds at most one row group's encoded bytes, rather
    than the whole file.
    """

    var options: WriterOptions
    var schema: WriteSchema
    var pending: List[List[UInt8]]
    """Encoded bytes not yet handed to a sink, in file order."""
    var pending_bytes: Int
    var flushed: Int
    """Bytes already handed to a sink. With `pending_bytes`, the position."""
    var row_groups: List[RowGroup]
    var offset_indexes: List[List[OffsetIndex]]
    var column_indexes: List[List[ColumnIndex]]
    var bloom_filters: List[List[List[UInt8]]]
    """Per row group and leaf, the serialised filter `finish_to` will write;
    empty where there is none."""
    var bloom_of_leaf: List[Int]
    """Each leaf's index in `options.bloom_filters`, or -1."""
    var num_rows: Int64
    var kv: List[KeyValue]
    var _started: Bool

    def __init__(out self, var options: WriterOptions):
        self.options = options^
        self.schema = WriteSchema()
        self.pending = List[List[UInt8]]()
        self.pending_bytes = 0
        self.flushed = 0
        self.row_groups = List[RowGroup]()
        self.offset_indexes = List[List[OffsetIndex]]()
        self.column_indexes = List[List[ColumnIndex]]()
        self.bloom_filters = List[List[List[UInt8]]]()
        self.bloom_of_leaf = List[Int]()
        self.num_rows = 0
        self.kv = List[KeyValue]()
        self._started = False

    def __init__(out self, *, deinit move: Self):
        self.options = move.options^
        self.schema = move.schema^
        self.pending = move.pending^
        self.pending_bytes = move.pending_bytes
        self.flushed = move.flushed
        self.row_groups = move.row_groups^
        self.offset_indexes = move.offset_indexes^
        self.column_indexes = move.column_indexes^
        self.bloom_filters = move.bloom_filters^
        self.bloom_of_leaf = move.bloom_of_leaf^
        self.num_rows = move.num_rows
        self.kv = move.kv^
        self._started = move._started

    def add_metadata(mut self, key: StringSpan, value: StringSpan):
        var e = KeyValue()
        e.key = String(key)
        e.value = String(value)
        self.kv.append(e^)

    def position(self) -> Int:
        """Bytes of the file produced so far, flushed or not."""
        return self.flushed + self.pending_bytes

    def _push(mut self, var bytes: List[UInt8]):
        self.pending_bytes += len(bytes)
        self.pending.append(bytes^)

    def _push_page(mut self, mut page: _EncodedPage):
        """Queue a page's header and body, moving rather than copying them."""
        var header = List[UInt8]()
        var body = List[UInt8]()
        swap(header, page.header)
        swap(body, page.body)
        self._push(header^)
        self._push(body^)

    def _resolved_workers(self) -> Int:
        """`num_workers` with `0` spelt out as the core count."""
        var w = self.options.num_workers
        if w == 0:
            w = num_cpus()
        if w < 1:
            w = 1
        return w

    def flush_to[S: ByteSink](mut self, mut sink: S) raises:
        """Hand every finished byte to `sink` and stop holding it."""
        for k in range(len(self.pending)):
            sink.write_bytes(Span(self.pending[k]))
        self.flushed += self.pending_bytes
        self.pending = List[List[UInt8]]()
        self.pending_bytes = 0

    def _start(mut self, arena: ArrayArena, roots: List[Int]) raises -> Int:
        """Check the batch, start the file on the first one; its row count."""
        if len(roots) == 0:
            raise Error("parquet.writer: a batch needs at least one column")
        check_variant_values(arena, roots)
        if not self._started:
            self.schema = build_write_schema(
                arena, roots, self.options.store_decimal_as_integer
            )
            self.bloom_of_leaf = _bloom_leaves(
                self.schema.leaves, self.options.bloom_filters
            )
            var magic = List[UInt8]()
            magic.extend(StringSpan("PAR1").as_bytes())
            self._push(magic^)
            self._started = True
        var rows = arena.nodes[roots[0]].length
        for r in roots:
            if arena.nodes[r].length != rows:
                raise Error(
                    String(
                        "parquet.writer: column '",
                        arena.nodes[r].name,
                        "' has ",
                        arena.nodes[r].length,
                        " rows but the batch has ",
                        rows,
                    )
                )
        return rows

    def write_batch(mut self, arena: ArrayArena, roots: List[Int]) raises:
        """Write one record batch, split into row groups of `row_group_size`.

        The encoded row groups stay in the writer until `flush_to`,
        `finish_to` or `finish`; `write_batch_to` flushes as it goes.
        """
        var rows = self._start(arena, roots)
        if rows == 0:
            # Still emit one (empty) row group, so the file keeps its columns.
            self._write_row_group(arena, roots, 0, 0)
            return
        var start = 0
        while start < rows:
            var end = start + self.options.row_group_size
            if end > rows:
                end = rows
            self._write_row_group(arena, roots, start, end)
            start = end

    def write_batch_to[
        S: ByteSink
    ](mut self, arena: ArrayArena, roots: List[Int], mut sink: S) raises:
        """`write_batch`, handing each row group to `sink` as soon as it is
        encoded, so the writer never holds more than one of them."""
        var rows = self._start(arena, roots)
        if rows == 0:
            self._write_row_group(arena, roots, 0, 0)
            self.flush_to(sink)
            return
        var start = 0
        while start < rows:
            var end = start + self.options.row_group_size
            if end > rows:
                end = rows
            self._write_row_group(arena, roots, start, end)
            self.flush_to(sink)
            start = end

    def _write_row_group(
        mut self, arena: ArrayArena, roots: List[Int], r0: Int, r1: Int
    ) raises:
        var n_leaves = len(self.schema.leaves)
        var cols = List[LeafBuffer]()
        for i in range(n_leaves):
            var b = LeafBuffer()
            b.values = PhysBuffer(
                physical_kind(self.schema.leaves[i].physical),
                physical_width(
                    self.schema.leaves[i].physical,
                    self.schema.leaves[i].type_length,
                ),
            )
            cols.append(b^)
        for k in range(len(roots)):
            if shred_flat(
                self.schema, self.schema.roots[k], arena, roots[k], r0, r1, cols
            ):
                continue
            for i in range(r0, r1):
                shred(
                    self.schema,
                    self.schema.roots[k],
                    arena,
                    roots[k],
                    i,
                    0,
                    0,
                    cols,
                )

        # Steps 1 and 2, each a loop here or one fan-out across threads.
        var ctx = _EncodeCtx(
            self.schema.leaves.copy(),
            cols^,
            self.options.copy(),
            self.bloom_of_leaf.copy(),
        )
        var workers = self._resolved_workers()
        if workers == 1:
            for k in range(n_leaves):
                _plan_task(k, ctx)
        else:
            parallel_for[_plan_task](n_leaves, ctx, num_workers=workers)
        _first_error(ctx.plan_errors)
        ctx.queue_pages()
        var n_tasks = len(ctx.task_leaf)
        if workers == 1:
            for k in range(n_tasks):
                _page_task[Self.Codecs](k, ctx)
        else:
            parallel_for[_page_task[Self.Codecs]](
                n_tasks, ctx, num_workers=workers
            )
        _first_error(ctx.page_errors)
        # The shredded values are not needed past here; let them go before
        # the encoded pages are laid out.
        ctx.bufs = List[LeafBuffer]()

        # Step 3, in file order.
        var rg = RowGroup()
        rg.num_rows = Int64(r1 - r0)
        rg.file_offset = Int64(self.position())
        var total_size: Int64 = 0
        var offs = List[OffsetIndex]()
        var cidx = List[ColumnIndex]()
        var blooms = List[List[UInt8]]()
        for i in range(n_leaves):
            var got = self._assemble_chunk(i, ctx)
            total_size += got[0].meta_data.value().total_uncompressed_size
            rg.columns.append(got[0].copy())
            offs.append(got[1].copy())
            cidx.append(got[2].copy())
            var bloom = List[UInt8]()
            swap(bloom, ctx.plans[i].bloom)
            blooms.append(bloom^)
        rg.total_byte_size = total_size
        rg.ordinal = Int16(len(self.row_groups))
        self.row_groups.append(rg^)
        self.offset_indexes.append(offs^)
        self.column_indexes.append(cidx^)
        self.bloom_filters.append(blooms^)
        self.num_rows += Int64(r1 - r0)

    def _assemble_chunk(
        mut self, leaf_index: Int, mut ctx: _EncodeCtx
    ) raises -> Tuple[ColumnChunk, OffsetIndex, ColumnIndex]:
        """Step 3 for one leaf: its pages end to end, and their metadata."""
        ref leaf = ctx.leaves[leaf_index]
        ref plan = ctx.plans[leaf_index]
        var codec = self.options.codec
        var chunk_start = self.position()
        var n_slots = 0
        var n_values = 0
        for p in range(len(plan.pages)):
            n_slots += plan.pages[p].s1 - plan.pages[p].s0
            n_values += plan.pages[p].nv
        var null_count = n_slots - n_values
        var task = ctx.leaf_first_task[leaf_index]
        var stop = ctx.leaf_first_task[leaf_index + 1]

        var encodings = List[Encoding]()
        encodings.append(Encoding.RLE)
        encodings.append(
            Encoding(
                Encoding.RLE_DICTIONARY.value if plan.use_dict else Encoding.PLAIN.value
            )
        )
        var dict_offset: Int64 = 0
        var dict_uncompressed: Int64 = 0
        var dict_compressed: Int64 = 0
        if plan.use_dict:
            encodings.append(Encoding.PLAIN)
            dict_offset = Int64(self.position())
            dict_uncompressed = Int64(ctx.pages[task].uncompressed)
            dict_compressed = Int64(ctx.pages[task].size())
            self._push_page(ctx.pages[task])
            task += 1

        var data_offset = Int64(self.position())
        var oi = OffsetIndex()
        var ci = ColumnIndex()
        var page_nulls = List[Int64]()
        var total_uncompressed: Int64 = 0
        var total_compressed: Int64 = 0
        var chunk_lo = List[UInt8]()
        var chunk_hi = List[UInt8]()
        var have_chunk_bounds = False
        var page = 0
        while task < stop:
            ref pp = plan.pages[page]
            ref ep = ctx.pages[task]
            var loc = PageLocation()
            loc.offset = Int64(self.position())
            loc.compressed_page_size = Int32(ep.size())
            loc.first_row_index = pp.first_row
            oi.page_locations.append(loc^)
            # The chunk's own bounds are the bounds of its pages, so the
            # values are never scanned a second time.
            if ep.has_bounds:
                if not have_chunk_bounds:
                    chunk_lo = ep.lo.copy()
                    chunk_hi = ep.hi.copy()
                    have_chunk_bounds = True
                else:
                    if _stat_less(leaf, Span(ep.lo), Span(chunk_lo)):
                        chunk_lo = ep.lo.copy()
                    if _stat_less(leaf, Span(chunk_hi), Span(ep.hi)):
                        chunk_hi = ep.hi.copy()
            ci.null_pages.append(not ep.has_bounds)
            var lo = List[UInt8]()
            var hi = List[UInt8]()
            swap(lo, ep.lo)
            swap(hi, ep.hi)
            ci.min_values.append(lo^)
            ci.max_values.append(hi^)
            page_nulls.append(Int64(pp.s1 - pp.s0 - pp.nv))
            total_uncompressed += Int64(ep.uncompressed)
            total_compressed += Int64(ep.size())
            self._push_page(ep)
            task += 1
            page += 1
        ci.boundary_order = BoundaryOrder.UNORDERED
        ci.null_counts = page_nulls^

        var cm = ColumnMetaData()
        cm.type_ = Type(leaf.physical)
        cm.encodings = encodings^
        cm.path_in_schema = leaf.path.copy()
        cm.codec = CompressionCodec(codec)
        cm.num_values = Int64(n_slots)
        cm.data_page_offset = data_offset
        if plan.use_dict:
            cm.dictionary_page_offset = dict_offset
            total_compressed += dict_compressed
            total_uncompressed += dict_uncompressed
        cm.total_uncompressed_size = total_uncompressed
        cm.total_compressed_size = total_compressed
        if self.options.write_statistics:
            var st = Statistics()
            st.null_count = Int64(null_count)
            if have_chunk_bounds:
                st.min_value = chunk_lo^
                st.max_value = chunk_hi^
                st.is_min_value_exact = True
                st.is_max_value_exact = True
            cm.statistics = st^
        var chunk = ColumnChunk()
        chunk.file_offset = Int64(chunk_start)
        chunk.meta_data = cm^
        return (chunk^, oi^, ci^)

    def finish_to[S: ByteSink](deinit self, mut sink: S) raises -> WrittenFile:
        """Write what is left — row groups not yet flushed, the bloom filters,
        the page indexes and the footer — to `sink`, and return the footer
        that was written.
        """
        if not self._started:
            raise Error("parquet.writer: nothing was written")
        self.flush_to(sink)
        var pos = self.flushed
        var groups = self.row_groups^
        # Bloom filters go after the last row group and before the page
        # indexes, one of the two places the format allows. Near the footer a
        # reader's speculative read of the file's tail often has them already.
        for g in range(len(groups)):
            for c in range(len(groups[g].columns)):
                ref bloom = self.bloom_filters[g][c]
                if len(bloom) == 0:
                    continue
                ref cm = groups[g].columns[c].meta_data.value()
                cm.bloom_filter_offset = Int64(pos)
                cm.bloom_filter_length = Int32(len(bloom))
                sink.write_bytes(Span(bloom))
                pos += len(bloom)
        if self.options.write_page_index:
            var tail = List[UInt8]()
            for g in range(len(groups)):
                for c in range(len(groups[g].columns)):
                    var w = TCompactProtocolWriter()
                    self.offset_indexes[g][c].write(w)
                    var body = w^.take()
                    groups[g].columns[c].offset_index_offset = Int64(
                        pos + len(tail)
                    )
                    groups[g].columns[c].offset_index_length = Int32(len(body))
                    tail.extend(Span(body))
            for g in range(len(groups)):
                for c in range(len(groups[g].columns)):
                    var w = TCompactProtocolWriter()
                    self.column_indexes[g][c].write(w)
                    var body = w^.take()
                    groups[g].columns[c].column_index_offset = Int64(
                        pos + len(tail)
                    )
                    groups[g].columns[c].column_index_length = Int32(len(body))
                    tail.extend(Span(body))
            sink.write_bytes(Span(tail))
            pos += len(tail)
        var meta = FileMetaData()
        meta.version = 2
        meta.schema = self.schema.elements.copy()
        meta.num_rows = self.num_rows
        meta.row_groups = groups^
        meta.created_by = self.options.created_by.copy()
        if len(self.kv):
            meta.key_value_metadata = self.kv.copy()
        var footer = write_footer(meta)
        var end = footer^
        write_footer_trailer(end, len(end))
        sink.write_bytes(Span(end))
        pos += len(end)
        return WrittenFile(meta^, pos)

    def finish(deinit self) raises -> List[UInt8]:
        """Close the file and return its bytes — those not already flushed."""
        var sink = ListSink()
        sink.bytes.reserve(self.pending_bytes + 4096)
        _ = self^.finish_to(sink)
        var out = List[UInt8]()
        swap(out, sink.bytes)
        return out^


def _bit_width(max_value: Int) -> Int:
    var w = 0
    var v = max_value
    while v > 0:
        w += 1
        v >>= 1
    return w


def _plain_bytes(leaf: WLeaf, values: PhysBuffer) raises -> List[UInt8]:
    return _plain_slice(leaf, values, 0, values.count)


def _plain_into(
    mut out: List[UInt8],
    leaf: WLeaf,
    values: PhysBuffer,
    start: Int,
    count: Int,
) raises:
    """PLAIN-encode `count` values straight onto the end of `out`, with no
    intermediate buffer."""
    if values.kind == PK_BOOL:
        var base = len(out)
        for k in range(count):
            var i = start + k
            if k % 8 == 0:
                out.append(0)
            if values.bool_at(i):
                out[base + k // 8] |= UInt8(1) << UInt8(k % 8)
        return
    if values.kind == PK_VAR:
        var off = values.offsets.unsafe_ptr()
        var total = Int(off.unsafe_load(start + count)) - Int(
            off.unsafe_load(start)
        )
        out.reserve(len(out) + total + 4 * count)
        for k in range(count):
            var lo = Int(off.unsafe_load(start + k))
            var hi = Int(off.unsafe_load(start + k + 1))
            var n = UInt32(hi - lo)
            for b in range(4):
                out.append(UInt8((n >> UInt32(8 * b)) & 0xFF))
            out.extend(Span(values.bytes)[lo:hi])
        return
    var w = values.width
    out.extend(Span(values.bytes)[start * w : (start + count) * w])


def _plain_slice(
    leaf: WLeaf, values: PhysBuffer, start: Int, count: Int
) raises -> List[UInt8]:
    """PLAIN-encode `count` values starting at `start`."""
    var out = List[UInt8]()
    if values.kind == PK_BOOL:
        for k in range(count):
            var i = start + k
            if k % 8 == 0:
                out.append(0)
            if values.bool_at(i):
                out[len(out) - 1] |= UInt8(1) << UInt8(k % 8)
        return out^
    if values.kind == PK_VAR:
        for k in range(count):
            var v = values.value_span(start + k)
            var n = UInt32(len(v))
            for b in range(4):
                out.append(UInt8((n >> UInt32(8 * b)) & 0xFF))
            out.extend(v)
        return out^
    var w = values.width
    out.extend(Span(values.bytes)[start * w : (start + count) * w])
    return out^
