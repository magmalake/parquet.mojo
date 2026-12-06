"""Shredding Variant columns for writing.

A shredded Variant column (parquet-format `VariantShredding.md`) keeps, beside
the `metadata` and `value` binaries, a `typed_value` that holds the values
which have a type chosen in advance as ordinary Parquet columns: a primitive,
an object's fields — each a `value`/`typed_value` pair of its own — or an
array's elements, again as such a pair. A value that does not fit the type
stays Variant-encoded in `value`; an object's fields that are not shredded
stay in `value` as a smaller object.

The caller says what to shred with a `VariantShredding`, and `shred_variant`
turns a plain `metadata`/`value` column into the shredded one, which
`ParquetWriter` writes as it is:

```mojo
from parquet.arrow import AT_INT64, AT_UTF8, ArrowType
from parquet.variant_shred import VariantShredding, shred_variant

var shape = VariantShredding.object(
    ["id", "tags"],
    [
        VariantShredding.primitive(ArrowType(AT_INT64)),
        VariantShredding.array(VariantShredding.primitive(ArrowType(AT_UTF8))),
    ],
)
var shredded = shred_variant(arena, col, shape)   # write this one instead
```

Readers — this repository's among them — put the rows back together into
the same values. Two kinds of value come back in a different but equal
encoding, because the column's type decides how a shredded value is encoded
on the way back:

* an integer is shredded into any integer column it fits (an int8 `1` into
  an `int64` column), as the Variant spec counts int8 to int64 as one exact
  numeric type; it reads back in the column's width;
* a decimal — decimal4, decimal8 or decimal16 — is shredded into any
  decimal column of the same scale whose precision holds its unscaled value
  (a decimal4 `1.25` into `decimal128(20, 2)`, a decimal16 `1.25` into
  `decimal128(5, 2)`); it reads back in the width the column's precision
  gives: decimal4 up to 9, decimal8 up to 18, decimal16 above. A decimal of
  another scale is not rescaled; it stays in `value`;
* a string is read back as a short string when it is under 64 bytes.

Everything else — and every value left in `value` — reads back byte for
byte.
"""

from arrow_mlake.arrow import (
    AT_BINARY,
    AT_BOOL,
    AT_DATE32,
    AT_DECIMAL128,
    AT_FIXED_SIZE_BINARY,
    AT_FLOAT32,
    AT_FLOAT64,
    AT_INT16,
    AT_INT32,
    AT_INT64,
    AT_INT8,
    AT_LIST,
    AT_STRUCT,
    AT_TIME64,
    AT_TIMESTAMP,
    AT_UTF8,
    TU_MICRO,
    TU_NANO,
    ArrayArena,
    ArrayData,
    ArrowType,
    at,
    bit_fill_valid,
    bit_set,
    store_u32,
    store_u64,
)
from parquet.variant import (
    MAX_VARIANT_DEPTH,
    VT_BINARY,
    VT_DATE,
    VT_DECIMAL16,
    VT_DECIMAL4,
    VT_DECIMAL8,
    VT_DOUBLE,
    VT_FALSE,
    VT_FLOAT,
    VT_INT16,
    VT_INT32,
    VT_INT64,
    VT_INT8,
    VT_STRING,
    VT_TIME_NTZ,
    VT_TIMESTAMP,
    VT_TIMESTAMP_NANOS,
    VT_TIMESTAMP_NTZ,
    VT_TIMESTAMP_NTZ_NANOS,
    VT_TRUE,
    VT_UUID,
    Variant,
    encode_object,
)
from parquet.variant_arrow import (
    binary_range,
    child_named,
    is_variant,
    unshredded_columns,
    valid_at,
)
from std.memory import bitcast

comptime SHRED_PRIMITIVE = 0
"""A `VariantShredding` node shredding a value as one primitive type."""
comptime SHRED_OBJECT = 1
"""A `VariantShredding` node shredding named fields of an object."""
comptime SHRED_ARRAY = 2
"""A `VariantShredding` node shredding the elements of an array."""


def shreddable_type(t: ArrowType) -> Bool:
    """Whether `t` can be a shredded primitive `typed_value`: the Arrow types
    for the Parquet types the shredding spec pairs with Variant primitives.

    `bool`, `int8`…`int64`, `float32`, `float64`, `date32`, `time64[us]`,
    `timestamp[us|ns]` with no time zone or `UTC`, `binary`, `utf8`, a
    16-byte `arrow.uuid` and `decimal128` with precision 1 to 38. The writer
    stores a shredded decimal of precision up to 9 as `INT32` and up to 18 as
    `INT64`, the spec's columns for decimal4 and decimal8, and a wider one as
    a 16-byte fixed-length array.
    """
    var id = t.id
    if (
        id == AT_BOOL
        or id == AT_INT8
        or id == AT_INT16
        or id == AT_INT32
        or id == AT_INT64
        or id == AT_FLOAT32
        or id == AT_FLOAT64
        or id == AT_DATE32
        or id == AT_BINARY
    ):
        return t.extension == ""
    if id == AT_UTF8:
        return t.extension == ""
    if id == AT_TIME64:
        return t.unit == TU_MICRO
    if id == AT_TIMESTAMP:
        return (t.unit == TU_MICRO or t.unit == TU_NANO) and (
            t.tz == "" or t.tz == "UTC"
        )
    if id == AT_DECIMAL128:
        return (
            t.precision >= 1
            and t.precision <= 38
            and t.scale >= 0
            and t.scale <= t.precision
        )
    if id == AT_FIXED_SIZE_BINARY:
        return t.byte_width == 16 and t.extension == "arrow.uuid"
    return False


struct VariantShredding(Copyable, Defaultable, Movable):
    """What to shred: a tree of primitive types, objects with named fields
    and arrays, built with `primitive`, `object` and `array`.

    Kept flat — every node in the lists below, children before parents, the
    last node the root — so that the type is not recursive.
    """

    var kinds: List[Int]
    """`SHRED_PRIMITIVE`, `SHRED_OBJECT` or `SHRED_ARRAY`, per node."""
    var types: List[ArrowType]
    """A primitive node's Arrow type; unused for the others."""
    var names: List[List[String]]
    """An object node's field names, in the order of its `kids`."""
    var kids: List[List[Int]]
    """An object node's fields, or an array node's one element."""

    def __init__(out self):
        """No node at all; use `primitive`, `object` or `array`."""
        self.kinds = List[Int]()
        self.types = List[ArrowType]()
        self.names = List[List[String]]()
        self.kids = List[List[Int]]()

    def root(self) -> Int:
        return len(self.kinds) - 1

    def _add(
        mut self,
        kind: Int,
        var type: ArrowType,
        var names: List[String],
        var kids: List[Int],
    ) -> Int:
        self.kinds.append(kind)
        self.types.append(type^)
        self.names.append(names^)
        self.kids.append(kids^)
        return len(self.kinds) - 1

    def _splice(mut self, other: Self) raises -> Int:
        """Append `other`'s nodes; the index its root has here."""
        if len(other.kinds) == 0:
            raise Error("parquet.variant: an empty VariantShredding")
        var base = len(self.kinds)
        for k in range(len(other.kinds)):
            var kids = List[Int]()
            for c in other.kids[k]:
                kids.append(c + base)
            _ = self._add(
                other.kinds[k],
                other.types[k].copy(),
                other.names[k].copy(),
                kids^,
            )
        return base + other.root()

    @staticmethod
    def primitive(var type: ArrowType) raises -> Self:
        """Shred values of one primitive type; see `shreddable_type`."""
        if not shreddable_type(type):
            raise Error(
                String(
                    "parquet.variant: cannot shred a Variant as ",
                    String(type),
                )
            )
        var s = Self()
        _ = s._add(SHRED_PRIMITIVE, type^, List[String](), List[Int]())
        return s^

    @staticmethod
    def object(names: List[String], fields: List[Self]) raises -> Self:
        """Shred the fields `names` of an object, field `names[i]` as
        `fields[i]`. Names must be distinct and not empty."""
        if len(names) != len(fields):
            raise Error(
                "parquet.variant: an object shredding needs one shape per name"
            )
        if len(names) == 0:
            raise Error("parquet.variant: an object shredding needs a field")
        for i in range(len(names)):
            if names[i].byte_length() == 0:
                raise Error("parquet.variant: a shredded field needs a name")
            for j in range(i):
                if names[j] == names[i]:
                    raise Error(
                        String(
                            "parquet.variant: field '",
                            names[i],
                            "' is shredded twice",
                        )
                    )
        var s = Self()
        var roots = List[Int]()
        for f in fields:
            roots.append(s._splice(f))
        _ = s._add(SHRED_OBJECT, at(AT_STRUCT), names.copy(), roots^)
        return s^

    @staticmethod
    def array(element: Self) raises -> Self:
        """Shred an array's elements, each as `element`."""
        var s = Self()
        var e = s._splice(element)
        _ = s._add(SHRED_ARRAY, at(AT_LIST), List[String](), [e])
        return s^


# ── the columns being built ────────────────────────────────────────────────


@fieldwise_init
struct _Slot(Copyable, Movable):
    """One `value`/`typed_value` pair being built: the top of the column, an
    object's field or an array's element."""

    var spec: Int
    """Its node in the `VariantShredding`."""
    var value: Int
    """Its `value` column in the local list."""
    var typed: Int
    """Its `typed_value` column in the local list."""
    var group: Int
    """The required group holding the pair, or -1 at the top."""
    var kids: List[Int]
    """Slots of an object's fields, or of an array's element."""


def _mark(mut a: ArrayData, valid: Bool):
    """Count one more row of `a`, null or not."""
    if not valid:
        if len(a.validity) == 0:
            bit_fill_valid(a.validity, a.length)
        a.null_count += 1
    if len(a.validity) > 0 or not valid:
        bit_set(a.validity, a.length, valid)
    a.length += 1


def _width(t: ArrowType) -> Int:
    var id = t.id
    if id == AT_INT8:
        return 1
    if id == AT_INT16:
        return 2
    if id == AT_INT32 or id == AT_FLOAT32 or id == AT_DATE32:
        return 4
    if id == AT_DECIMAL128:
        return 16
    if id == AT_FIXED_SIZE_BINARY:
        return t.byte_width
    return 8


def _null_row(mut a: ArrayData):
    """A null row of a leaf: placeholder storage, and the bit cleared."""
    var id = a.type.id
    if id == AT_BINARY or id == AT_UTF8:
        a.offsets.append(Int32(len(a.values)))
    elif id == AT_BOOL:
        bit_set(a.values, a.length, False)
    else:
        for _ in range(_width(a.type)):
            a.values.append(0)
    _mark(a, False)


def _put_bytes(mut a: ArrayData, b: Span[UInt8, _]) raises:
    """A present row of a binary or string array."""
    a.values.extend(b)
    if len(a.values) > 0x7FFFFFFF:
        raise Error(
            String(
                "parquet.variant: shredded column '",
                a.name,
                "' holds more than 2 GiB in one batch",
            )
        )
    a.offsets.append(Int32(len(a.values)))
    _mark(a, True)


def _binary(var name: String) -> ArrayData:
    var a = ArrayData(at(AT_BINARY), name^)
    a.nullable = True
    a.offsets.append(0)
    return a^


def _group(var name: String) -> ArrayData:
    var a = ArrayData(at(AT_STRUCT), name^)
    a.nullable = False
    return a^


def _plan(
    spec: VariantShredding,
    node: Int,
    mut cols: List[ArrayData],
    mut slots: List[_Slot],
    depth: Int,
) raises -> Int:
    """Lay out the columns for spec node `node`; its slot."""
    if depth > MAX_VARIANT_DEPTH:
        raise Error("parquet.variant: shredding nested too deeply")
    var value = len(cols)
    cols.append(_binary(String("value")))
    var typed = len(cols)
    var kind = spec.kinds[node]
    var t = ArrayData(spec.types[node].copy(), String("typed_value"))
    t.nullable = True
    if kind == SHRED_ARRAY or t.type.id == AT_BINARY or t.type.id == AT_UTF8:
        t.offsets.append(0)
    cols.append(t^)
    var me = len(slots)
    slots.append(_Slot(node, value, typed, -1, List[Int]()))
    if kind == SHRED_PRIMITIVE:
        return me
    var n = len(spec.kids[node])
    for i in range(n):
        var g = len(cols)
        if kind == SHRED_OBJECT:
            cols.append(_group(spec.names[node][i].copy()))
        else:
            cols.append(_group(String("element")))
        var k = _plan(spec, spec.kids[node][i], cols, slots, depth + 1)
        slots[k].group = g
        cols[g].children.append(slots[k].value)
        cols[g].children.append(slots[k].typed)
        slots[me].kids.append(k)
        cols[typed].children.append(g)
    return me


def _fits(v: Int64, width: Int) -> Bool:
    if width == 1:
        return v >= -128 and v <= 127
    if width == 2:
        return v >= -32768 and v <= 32767
    if width == 4:
        return v >= -2147483648 and v <= 2147483647
    return True


def _try_typed(mut a: ArrayData, v: Variant) raises -> Bool:
    """Append `v` to primitive `typed_value` `a` if it is a value of that
    type; False, with `a` untouched, if it is not."""
    var id = a.type.id
    var vt = v.type_id()
    if id == AT_BOOL:
        if vt != VT_TRUE and vt != VT_FALSE:
            return False
        bit_set(a.values, a.length, vt == VT_TRUE)
    elif id == AT_INT8 or id == AT_INT16 or id == AT_INT32 or id == AT_INT64:
        if (
            vt != VT_INT8
            and vt != VT_INT16
            and vt != VT_INT32
            and vt != VT_INT64
        ):
            return False
        var x = v.as_int()
        var width = _width(a.type)
        if not _fits(x, width):
            return False
        var u = bitcast[DType.uint64](x)
        for k in range(width):
            a.values.append(UInt8((u >> UInt64(8 * k)) & 0xFF))
    elif id == AT_FLOAT32:
        if vt != VT_FLOAT:
            return False
        store_u32(a.values, bitcast[DType.uint32](v.as_float()))
    elif id == AT_FLOAT64:
        if vt != VT_DOUBLE:
            return False
        store_u64(a.values, bitcast[DType.uint64](v.as_double()))
    elif id == AT_DECIMAL128:
        if vt != VT_DECIMAL4 and vt != VT_DECIMAL8 and vt != VT_DECIMAL16:
            return False
        if v.decimal_scale() != a.type.scale:
            return False
        var x = v.decimal_unscaled()
        var mag = -x if x < 0 else x
        var lim = Int128(1)
        for _ in range(a.type.precision):
            lim *= 10
        if mag >= lim:
            return False
        var u = bitcast[DType.uint128](x)
        for k in range(16):
            a.values.append(UInt8((u >> UInt128(8 * k)) & UInt128(0xFF)))
    elif id == AT_DATE32:
        if vt != VT_DATE:
            return False
        store_u32(a.values, bitcast[DType.uint32](v.as_date()))
    elif id == AT_TIME64:
        if vt != VT_TIME_NTZ:
            return False
        store_u64(a.values, bitcast[DType.uint64](v.as_timestamp()))
    elif id == AT_TIMESTAMP:
        var utc = a.type.tz == "UTC"
        var want: Int
        if a.type.unit == TU_NANO:
            want = VT_TIMESTAMP_NANOS if utc else VT_TIMESTAMP_NTZ_NANOS
        else:
            want = VT_TIMESTAMP if utc else VT_TIMESTAMP_NTZ
        if vt != want:
            return False
        store_u64(a.values, bitcast[DType.uint64](v.as_timestamp()))
    elif id == AT_BINARY:
        if vt != VT_BINARY:
            return False
        _put_bytes(a, v.as_binary())
        return True
    elif id == AT_UTF8:
        if vt != VT_STRING:
            return False
        _put_bytes(a, v.string_bytes())
        return True
    elif id == AT_FIXED_SIZE_BINARY:
        if vt != VT_UUID:
            return False
        a.values.extend(v.as_uuid())
    else:
        return False
    _mark(a, True)
    return True


def _missing(
    mut cols: List[ArrayData],
    slots: List[_Slot],
    spec: VariantShredding,
    s: Int,
):
    """Slot `s` holds no value: `value` and `typed_value` both null."""
    _null_row(cols[slots[s].value])
    _typed_null(cols, slots, spec, s)


def _typed_null(
    mut cols: List[ArrayData],
    slots: List[_Slot],
    spec: VariantShredding,
    s: Int,
):
    """A null `typed_value` in slot `s`. A null object still gives each of
    its fields a row, as a struct's children run as long as it does."""
    ref slot = slots[s]
    var kind = spec.kinds[slot.spec]
    if kind == SHRED_PRIMITIVE:
        _null_row(cols[slot.typed])
        return
    if kind == SHRED_OBJECT:
        for k in slot.kids:
            _mark(cols[slots[k].group], True)
            _missing(cols, slots, spec, k)
    else:
        var g = slots[slot.kids[0]].group
        cols[slot.typed].offsets.append(Int32(cols[g].length))
    _mark(cols[slot.typed], False)


def _put(
    mut cols: List[ArrayData],
    slots: List[_Slot],
    spec: VariantShredding,
    s: Int,
    v: Variant,
) raises:
    """Shred `v` into slot `s`."""
    ref slot = slots[s]
    var kind = spec.kinds[slot.spec]
    if kind == SHRED_PRIMITIVE:
        if _try_typed(cols[slot.typed], v):
            _null_row(cols[slot.value])
        else:
            _put_bytes(cols[slot.value], v.value)
            _null_row(cols[slot.typed])
        return
    if kind == SHRED_OBJECT:
        if not v.is_object():
            _put_bytes(cols[slot.value], v.value)
            _typed_null(cols, slots, spec, s)
            return
        ref names = spec.names[slot.spec]
        for i in range(len(slot.kids)):
            var k = slot.kids[i]
            _mark(cols[slots[k].group], True)
            var got = v.field(names[i])
            if got:
                _put(cols, slots, spec, k, got.value())
            else:
                _missing(cols, slots, spec, k)
        _mark(cols[slot.typed], True)
        # The fields not shredded stay in `value`, as a smaller object with
        # the same field ids.
        var rest_names = List[List[UInt8]]()
        var rest_ids = List[Int]()
        var rest_values = List[List[UInt8]]()
        for j in range(v.num_elements()):
            var id = v.field_id(j)
            var key = v.metadata.key_bytes(id)
            var shredded = False
            for i in range(len(names)):
                if names[i].as_bytes() == key:
                    shredded = True
                    break
            if shredded:
                continue
            var name = List[UInt8]()
            name.extend(key)
            var fb = List[UInt8]()
            fb.extend(v.field_at(j).value)
            rest_names.append(name^)
            rest_ids.append(id)
            rest_values.append(fb^)
        if len(rest_values) == 0:
            _null_row(cols[slot.value])
        else:
            var buf = List[UInt8]()
            encode_object(buf, rest_names, rest_ids, rest_values)
            _put_bytes(cols[slot.value], Span(buf))
        return
    if not v.is_array():
        _put_bytes(cols[slot.value], v.value)
        _typed_null(cols, slots, spec, s)
        return
    _null_row(cols[slot.value])
    var k = slot.kids[0]
    var g = slots[k].group
    for j in range(v.num_elements()):
        _mark(cols[g], True)
        _put(cols, slots, spec, k, v.element(j))
    cols[slot.typed].offsets.append(Int32(cols[g].length))
    _mark(cols[slot.typed], True)


def _shred_rows(
    top: ArrayData,
    ma: ArrayData,
    va: ArrayData,
    spec: VariantShredding,
    mut cols: List[ArrayData],
    slots: List[_Slot],
) raises -> ArrayData:
    """Shred every row of the plain Variant `top` (`ma`/`va` its two
    binaries) into `cols`; the `metadata` column to go with them."""
    var meta = ArrayData(at(AT_BINARY), ma.name.copy())
    meta.nullable = False
    meta.field_id = ma.field_id
    meta.offsets.append(0)
    for row in range(top.length):
        if not valid_at(top, row):
            meta.offsets.append(Int32(len(meta.values)))
            _missing(cols, slots, spec, 0)
            continue
        var mr = binary_range(ma, row)
        var mspan = Span(ma.values)[mr[0] : mr[1]]
        meta.values.extend(mspan)
        meta.offsets.append(Int32(len(meta.values)))
        if not valid_at(va, row):
            _missing(cols, slots, spec, 0)
            continue
        var vr = binary_range(va, row)
        try:
            var v = Variant(mspan, Span(va.values)[vr[0] : vr[1]])
            _put(cols, slots, spec, 0, v)
        except e:
            raise Error(
                String(
                    "parquet.variant: shredding Variant column '",
                    top.name,
                    "', row ",
                    row,
                    " — ",
                    e,
                )
            )
    if len(meta.values) > 0x7FFFFFFF:
        raise Error(
            String(
                "parquet.variant: Variant column '",
                top.name,
                "' holds more than 2 GiB of metadata in one batch",
            )
        )
    meta.length = top.length
    return meta^


def _commit(mut arena: ArrayArena, mut cols: List[ArrayData], i: Int) -> Int:
    """Move local column `i` and everything under it into `arena`, children
    first; its index there."""
    var kids = cols[i].children.copy()
    var mapped = List[Int]()
    for k in kids:
        mapped.append(_commit(arena, cols, k))
    var a = ArrayData()
    swap(a, cols[i])
    a.children = mapped^
    return arena.add(a^)


def shred_variant(
    mut arena: ArrayArena, node: Int, shredding: VariantShredding
) raises -> Int:
    """Add a copy of Variant column `node` shredded as `shredding` to `arena`
    and return its index; `node` itself is left as it was.

    The copy is the struct `ParquetWriter` writes as a shredded Variant
    group: the same `metadata`, a nullable `value` and a `typed_value` laid
    out as the shredding spec says. Per row and per shredded path:

    * a value of the shredded type goes to `typed_value`, and `value` is
      null; any other value stays Variant-encoded in `value`;
    * an object shreds the listed fields that it has; a listed field it
      lacks is null in both columns (missing), and the fields not listed
      stay in `value` as an object of their own;
    * an array shreds every element; a null element goes to `value` as the
      Variant null, since an array element cannot be missing;
    * a null row is null in both, with an empty `metadata`.

    A column already shredded is put back together first, so this also
    re-shreds one to another shape. Raises if `node` is not a Variant column
    or a row is not a valid Variant.
    """
    if (
        node < 0
        or node >= len(arena.nodes)
        or not is_variant(arena.nodes[node])
    ):
        raise Error("parquet.variant: shred_variant needs a Variant column")
    if len(shredding.kinds) == 0:
        raise Error("parquet.variant: an empty VariantShredding")
    var cols = List[ArrayData]()
    var slots = List[_Slot]()
    _ = _plan(shredding, shredding.root(), cols, slots, 0)
    var meta: ArrayData
    var value_id: Int32
    if child_named(arena, node, "typed_value") < 0:
        var m = child_named(arena, node, "metadata")
        var v = child_named(arena, node, "value")
        if m < 0 or v < 0:
            raise Error(
                String(
                    "parquet.variant: Variant column '",
                    arena.nodes[node].name,
                    "' needs 'metadata' and 'value'",
                )
            )
        value_id = arena.nodes[v].field_id
        meta = _shred_rows(
            arena.nodes[node],
            arena.nodes[m],
            arena.nodes[v],
            shredding,
            cols,
            slots,
        )
    else:
        var pair = unshredded_columns(arena, node)
        value_id = pair[1].field_id
        meta = _shred_rows(
            arena.nodes[node], pair[0], pair[1], shredding, cols, slots
        )
    cols[slots[0].value].field_id = value_id
    var m_at = arena.add(meta^)
    var v_at = _commit(arena, cols, slots[0].value)
    var t_at = _commit(arena, cols, slots[0].typed)
    ref s = arena.nodes[node]
    var top = ArrayData(s.type.copy(), s.name.copy())
    top.nullable = s.nullable
    top.field_id = s.field_id
    top.length = s.length
    top.null_count = s.null_count
    top.validity = s.validity.copy()
    top.children.append(m_at)
    top.children.append(v_at)
    top.children.append(t_at)
    return arena.add(top^)
