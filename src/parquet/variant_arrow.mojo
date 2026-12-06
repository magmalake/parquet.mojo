"""Variant columns as Arrow arrays: build them, unshred them, check them.

On the Arrow side a Variant column is what the Arrow canonical extension
`arrow.parquet.variant` says: a struct with a non-nullable binary `metadata`
child and a binary `value` child, the struct's type carrying the extension
name. That is how `ParquetReader` returns one and what `ParquetWriter` takes.

A *shredded* column (parquet-format `VariantShredding.md`) also has a
`typed_value` child — a primitive, a struct of per-field `value`/`typed_value`
pairs, or a list of such pairs. `unshredded_columns` puts every row back
together into a plain `metadata`/`value` pair, so callers only ever see one
representation; the reader calls it for every shredded column it reads.
`parquet.variant_shred` goes the other way for the writer, which takes either
form and checks a shredded one against the spec's rules row by row.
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
    AT_LARGE_BINARY,
    AT_LARGE_LIST,
    AT_LARGE_UTF8,
    AT_LIST,
    AT_MAP,
    AT_STRUCT,
    AT_TIME64,
    AT_TIMESTAMP,
    AT_UTF8,
    TU_MICRO,
    TU_NANO,
    ArrayArena,
    ArrayData,
    at,
    bit_fill_valid,
    bit_get,
    bit_set,
    load_f32,
    load_f64,
    load_i32,
    load_i64,
)
from parquet.variant import (
    MAX_VARIANT_DEPTH,
    VARIANT_EXTENSION,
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
    encode_int_as,
    encode_null,
    encode_object,
    encode_string,
    encode_time,
    encode_timestamp,
    encode_uuid,
    validate_variant,
    VT_INT16,
    VT_INT32,
    VT_INT64,
    VT_INT8,
)
from std.memory import bitcast


def is_variant(a: ArrayData) -> Bool:
    """Whether `a` is a Variant column: a struct with the extension name."""
    return a.type.id == AT_STRUCT and a.type.extension == VARIANT_EXTENSION


def child_named(arena: ArrayArena, node: Int, name: StringSpan) -> Int:
    """The child of `node` called `name`, or -1. Variant groups are accessed
    by name, never by position."""
    ref kids = arena.nodes[node].children
    for k in range(len(kids)):
        if arena.nodes[kids[k]].name == name:
            return kids[k]
    return -1


@always_inline
def valid_at(a: ArrayData, i: Int) -> Bool:
    """Row `i` of `a` is not null. No bitmap means no nulls."""
    if len(a.validity) == 0:
        return True
    return bit_get(Span(a.validity), i)


def binary_range(a: ArrayData, i: Int) raises -> Tuple[Int, Int]:
    """Where row `i` of a binary or string array lies in its `values`."""
    var lo: Int
    var hi: Int
    if a.type.id == AT_BINARY or a.type.id == AT_UTF8:
        if i + 1 >= len(a.offsets):
            raise Error(
                String("parquet.variant: binary '", a.name, "' has no row ", i)
            )
        lo = Int(a.offsets[i])
        hi = Int(a.offsets[i + 1])
    elif a.type.id == AT_LARGE_BINARY or a.type.id == AT_LARGE_UTF8:
        if i + 1 >= len(a.large_offsets):
            raise Error(
                String("parquet.variant: binary '", a.name, "' has no row ", i)
            )
        lo = Int(a.large_offsets[i])
        hi = Int(a.large_offsets[i + 1])
    else:
        raise Error(
            String(
                "parquet.variant: '",
                a.name,
                "' is ",
                String(a.type),
                ", not binary",
            )
        )
    if lo < 0 or hi < lo or hi > len(a.values):
        raise Error(
            String(
                "parquet.variant: row ",
                i,
                " of '",
                a.name,
                "' points outside its buffer",
            )
        )
    return (lo, hi)


def _is_binary(a: ArrayData) -> Bool:
    return a.type.id == AT_BINARY or a.type.id == AT_LARGE_BINARY


def _variant_parts(arena: ArrayArena, node: Int) raises -> Tuple[Int, Int, Int]:
    """The `metadata`, `value` and `typed_value` children of a Variant struct
    (-1 where absent), checked for the shape the spec requires."""
    ref a = arena.nodes[node]
    var m = child_named(arena, node, "metadata")
    var v = child_named(arena, node, "value")
    var t = child_named(arena, node, "typed_value")
    if m < 0 or not _is_binary(arena.nodes[m]):
        raise Error(
            String(
                "parquet.variant: Variant column '",
                a.name,
                "' needs a binary 'metadata' child",
            )
        )
    if v >= 0 and not _is_binary(arena.nodes[v]):
        raise Error(
            String(
                "parquet.variant: 'value' of Variant column '",
                a.name,
                "' is not binary",
            )
        )
    if v < 0 and t < 0:
        raise Error(
            String(
                "parquet.variant: Variant column '",
                a.name,
                "' has neither 'value' nor 'typed_value'",
            )
        )
    return (m, v, t)


# ── unshredding ────────────────────────────────────────────────────────────


def _fixed_at(a: ArrayData, row: Int, width: Int) raises -> Int:
    """Byte offset of row `row` of a fixed-width array, bounds-checked."""
    var at = row * width
    if row < 0 or at + width > len(a.values):
        raise Error(
            String(
                "parquet.variant: row ",
                row,
                " of '",
                a.name,
                "' is past its buffer",
            )
        )
    return at


def _shredded_unsupported(a: ArrayData) -> Error:
    return Error(
        String(
            "parquet.variant: unsupported shredded value type ",
            String(a.type),
            " in '",
            a.name,
            "'",
        )
    )


def _encode_typed(a: ArrayData, row: Int, mut out: List[UInt8]) raises:
    """Row `row` of a shredded primitive `typed_value`, Variant-encoded in the
    type the Variant Shredding table pairs with its Parquet type."""
    var id = a.type.id
    var buf = Span(a.values)
    if id == AT_BOOL:
        if row < 0 or (row >> 3) >= len(a.values):
            raise Error("parquet.variant: boolean row past its buffer")
        encode_bool(out, bit_get(buf, row))
    elif id == AT_INT8:
        var at = _fixed_at(a, row, 1)
        encode_int_as(out, Int64(bitcast[DType.int8](buf[at])), VT_INT8)
    elif id == AT_INT16:
        var at = _fixed_at(a, row, 2)
        var u = UInt16(buf[at]) | (UInt16(buf[at + 1]) << 8)
        encode_int_as(out, Int64(bitcast[DType.int16](u)), VT_INT16)
    elif id == AT_INT32:
        _ = _fixed_at(a, row, 4)
        encode_int_as(out, Int64(load_i32(buf, row)), VT_INT32)
    elif id == AT_INT64:
        _ = _fixed_at(a, row, 8)
        encode_int_as(out, load_i64(buf, row), VT_INT64)
    elif id == AT_FLOAT32:
        _ = _fixed_at(a, row, 4)
        encode_float(out, load_f32(buf, row))
    elif id == AT_FLOAT64:
        _ = _fixed_at(a, row, 8)
        encode_double(out, load_f64(buf, row))
    elif id == AT_DECIMAL128:
        var at = _fixed_at(a, row, 16)
        var lo = UInt128(0)
        for k in range(16):
            lo |= UInt128(buf[at + k]) << UInt128(8 * k)
        var p = a.type.precision
        if p < 1 or p > 38:
            raise _shredded_unsupported(a)
        encode_decimal(out, bitcast[DType.int128](lo), a.type.scale, p)
    elif id == AT_DATE32:
        _ = _fixed_at(a, row, 4)
        encode_date(out, load_i32(buf, row))
    elif id == AT_TIME64:
        if a.type.unit != TU_MICRO:
            raise _shredded_unsupported(a)
        _ = _fixed_at(a, row, 8)
        encode_time(out, load_i64(buf, row))
    elif id == AT_TIMESTAMP:
        if a.type.unit != TU_MICRO and a.type.unit != TU_NANO:
            raise _shredded_unsupported(a)
        if a.type.tz != "" and a.type.tz != "UTC":
            raise _shredded_unsupported(a)
        _ = _fixed_at(a, row, 8)
        encode_timestamp(
            out, load_i64(buf, row), a.type.tz == "UTC", a.type.unit == TU_NANO
        )
    elif id == AT_BINARY or id == AT_LARGE_BINARY:
        var r = binary_range(a, row)
        encode_binary(out, buf[r[0] : r[1]])
    elif (id == AT_UTF8 or id == AT_LARGE_UTF8) and a.type.extension == "":
        var r = binary_range(a, row)
        encode_string(out, buf[r[0] : r[1]])
    elif (
        id == AT_FIXED_SIZE_BINARY
        and a.type.byte_width == 16
        and a.type.extension == "arrow.uuid"
    ):
        var at = _fixed_at(a, row, 16)
        encode_uuid(out, buf[at : at + 16])
    else:
        raise _shredded_unsupported(a)


def _check_typed(arena: ArrayArena, t: Int, depth: Int) raises:
    """Raise unless every `typed_value` in the subtree `t` has a type the
    Variant Shredding spec allows — checked once per column, so a disallowed
    type is refused even where every row of it is null."""
    if depth > MAX_VARIANT_DEPTH:
        raise Error("parquet.variant: shredding nested too deeply")
    ref a = arena.nodes[t]
    var id = a.type.id
    if id == AT_STRUCT:
        for c in a.children:
            var ft = child_named(arena, c, "typed_value")
            if ft >= 0:
                _check_typed(arena, ft, depth + 1)
        return
    if id == AT_LIST or id == AT_LARGE_LIST:
        if len(a.children) != 1:
            raise _shredded_unsupported(a)
        var et = child_named(arena, a.children[0], "typed_value")
        if et >= 0:
            _check_typed(arena, et, depth + 1)
        return
    var ok = (
        id == AT_BOOL
        or id == AT_INT8
        or id == AT_INT16
        or id == AT_INT32
        or id == AT_INT64
        or id == AT_FLOAT32
        or id == AT_FLOAT64
        or id == AT_DATE32
        or id == AT_BINARY
        or id == AT_LARGE_BINARY
    )
    if id == AT_DECIMAL128:
        ok = a.type.precision >= 1 and a.type.precision <= 38
    elif id == AT_TIME64:
        ok = a.type.unit == TU_MICRO
    elif id == AT_TIMESTAMP:
        ok = (a.type.unit == TU_MICRO or a.type.unit == TU_NANO) and (
            a.type.tz == "" or a.type.tz == "UTC"
        )
    elif id == AT_UTF8 or id == AT_LARGE_UTF8:
        ok = a.type.extension == ""
    elif id == AT_FIXED_SIZE_BINARY:
        ok = a.type.byte_width == 16 and a.type.extension == "arrow.uuid"
    if not ok:
        raise _shredded_unsupported(a)


def _conflict(arena: ArrayArena, node: Int, what: StringSpan) -> Error:
    return Error(
        String(
            "parquet.variant: invalid shredded variant in '",
            arena.nodes[node].name,
            "': ",
            what,
        )
    )


def _rebuild(
    arena: ArrayArena,
    v: Int,
    t: Int,
    row: Int,
    meta: VariantMetadata,
    mut out: List[UInt8],
    depth: Int,
) raises -> Bool:
    """Append the value that `value` child `v` and `typed_value` child `t`
    (either may be -1) hold at `row`. False when both are null — the value is
    missing."""
    if depth > MAX_VARIANT_DEPTH:
        raise Error(
            String(
                "parquet.variant: shredding nested deeper than ",
                MAX_VARIANT_DEPTH,
                " levels",
            )
        )
    var have_v = v >= 0 and valid_at(arena.nodes[v], row)
    var have_t = t >= 0 and valid_at(arena.nodes[t], row)
    if not have_t:
        if not have_v:
            return False
        ref va = arena.nodes[v]
        var r = binary_range(va, row)
        out.extend(Span(va.values)[r[0] : r[1]])
        return True

    ref ta = arena.nodes[t]
    var kind = ta.type.id
    if kind == AT_STRUCT:
        # A shredded object: one required struct per field, each a
        # `value`/`typed_value` pair of its own.
        var names = List[List[UInt8]]()
        var ids = List[Int]()
        var values = List[List[UInt8]]()
        for k in range(len(ta.children)):
            var f = ta.children[k]
            var fv = child_named(arena, f, "value")
            var ft = child_named(arena, f, "typed_value")
            if fv < 0 and ft < 0:
                raise _conflict(
                    arena,
                    f,
                    "a shredded field needs 'value' or 'typed_value'",
                )
            var buf = List[UInt8]()
            if not _rebuild(arena, fv, ft, row, meta, buf, depth + 1):
                continue
            var name = List[UInt8]()
            name.extend(arena.nodes[f].name.as_bytes())
            var id = meta.find(Span(name))
            if id < 0:
                raise _conflict(
                    arena,
                    f,
                    "the shredded field name is not in the row's metadata",
                )
            names.append(name^)
            ids.append(id)
            values.append(buf^)
        if have_v:
            # Partially shredded: the rest of the fields are in `value`.
            ref va = arena.nodes[v]
            var r = binary_range(va, row)
            var rest = Variant(meta.copy(), Span(va.values)[r[0] : r[1]])
            if not rest.is_object():
                raise _conflict(
                    arena, v, "a non-object value with shredded fields"
                )
            for k in range(rest.num_elements()):
                var id = rest.field_id(k)
                var name = List[UInt8]()
                name.extend(meta.key_bytes(id))
                # A shredded field must never also be in `value` — whether or
                # not this row has it — so either copy is a conflict.
                for j in range(len(ta.children)):
                    if arena.nodes[ta.children[j]].name.as_bytes() == Span(
                        name
                    ):
                        raise _conflict(
                            arena,
                            v,
                            "a shredded field is also in value",
                        )
                var fb = List[UInt8]()
                fb.extend(rest.field_at(k).value)
                names.append(name^)
                ids.append(id)
                values.append(fb^)
        encode_object(out, names, ids, values)
        return True

    if have_v:
        raise _conflict(arena, v, "conflicting value and typed_value")

    if kind == AT_LIST or kind == AT_LARGE_LIST:
        var e = ta.children[0]
        var ev = child_named(arena, e, "value")
        var et = child_named(arena, e, "typed_value")
        if ev < 0 and et < 0:
            raise _conflict(
                arena, e, "a shredded element needs 'value' or 'typed_value'"
            )
        var lo: Int
        var hi: Int
        if kind == AT_LIST:
            if row + 1 >= len(ta.offsets):
                raise _conflict(arena, t, "list offsets are short")
            lo = Int(ta.offsets[row])
            hi = Int(ta.offsets[row + 1])
        else:
            if row + 1 >= len(ta.large_offsets):
                raise _conflict(arena, t, "list offsets are short")
            lo = Int(ta.large_offsets[row])
            hi = Int(ta.large_offsets[row + 1])
        if lo < 0 or hi < lo or hi > arena.nodes[e].length:
            raise _conflict(arena, t, "list offsets are out of range")
        var elems = List[List[UInt8]]()
        for j in range(lo, hi):
            var buf = List[UInt8]()
            if not _rebuild(arena, ev, et, j, meta, buf, depth + 1):
                # An array cannot have a missing element; the spec's
                # "missing where a value is required" rule makes it null.
                encode_null(buf)
            elems.append(buf^)
        encode_array(out, elems)
        return True

    if kind == AT_MAP:
        raise _shredded_unsupported(ta)
    _encode_typed(ta, row, out)
    return True


def unshredded_columns(
    arena: ArrayArena, node: Int
) raises -> Tuple[ArrayData, ArrayData]:
    """The `metadata` and `value` arrays of the Variant struct `node`, with any
    `typed_value` folded back into `value`.

    A row where the struct is null comes out null in `value` (and empty in
    `metadata`); a row whose value is missing everywhere comes out as the
    Variant null `00`, as the spec requires. A file that breaks the shredding
    rules — a value in both columns, a non-object next to shredded fields, an
    array element missing, a `typed_value` type the spec does not allow —
    raises an error naming the column.
    """
    ref s = arena.nodes[node]
    var parts = _variant_parts(arena, node)
    var m = parts[0]
    var v = parts[1]
    var t = parts[2]
    if t >= 0:
        try:
            _check_typed(arena, t, 0)
        except e:
            raise Error(
                String("parquet.variant: Variant column '", s.name, "' — ", e)
            )
    ref ma = arena.nodes[m]
    var meta_out = ArrayData(at(AT_BINARY), ma.name.copy())
    meta_out.nullable = False
    meta_out.field_id = ma.field_id
    var value_out = ArrayData(at(AT_BINARY), String("value"))
    value_out.nullable = True
    if v >= 0:
        value_out.field_id = arena.nodes[v].field_id
    meta_out.offsets.append(0)
    value_out.offsets.append(0)
    var buf = List[UInt8]()
    for row in range(s.length):
        if not valid_at(s, row):
            meta_out.offsets.append(Int32(len(meta_out.values)))
            if len(value_out.validity) == 0:
                bit_fill_valid(value_out.validity, s.length)
            bit_set(value_out.validity, row, False)
            value_out.null_count += 1
            value_out.offsets.append(Int32(len(value_out.values)))
            continue
        var r = binary_range(ma, row)
        var mspan = Span(ma.values)[r[0] : r[1]]
        buf.clear()
        try:
            var meta = VariantMetadata(mspan)
            if not _rebuild(arena, v, t, row, meta, buf, 0):
                encode_null(buf)
        except e:
            raise Error(
                String(
                    "parquet.variant: Variant column '",
                    s.name,
                    "', row ",
                    row,
                    " — ",
                    e,
                )
            )
        meta_out.values.extend(mspan)
        meta_out.offsets.append(Int32(len(meta_out.values)))
        value_out.values.extend(Span(buf))
        if len(value_out.values) > 0x7FFFFFFF:
            raise Error(
                String(
                    "parquet.variant: Variant column '",
                    s.name,
                    "' holds more than 2 GiB of values in one batch",
                )
            )
        value_out.offsets.append(Int32(len(value_out.values)))
    meta_out.length = s.length
    value_out.length = s.length
    return (meta_out^, value_out^)


def unshred_variant(mut arena: ArrayArena, node: Int) raises -> Int:
    """Add an unshredded copy of Variant struct `node` to `arena` and return
    its index; `node` itself is left as it was."""
    var cols = unshredded_columns(arena, node)
    var m = arena.add(cols[0].copy())
    var v = arena.add(cols[1].copy())
    var top = _struct_like(arena.nodes[node])
    top.children.append(m)
    top.children.append(v)
    return arena.add(top^)


def _struct_like(s: ArrayData) -> ArrayData:
    """A struct with `s`'s type, name, nullability and validity but no
    children."""
    var top = ArrayData(s.type.copy(), s.name.copy())
    top.nullable = s.nullable
    top.field_id = s.field_id
    top.length = s.length
    top.null_count = s.null_count
    top.validity = s.validity.copy()
    return top^


def replace_with_unshredded(
    mut arena: ArrayArena, node: Int, mark: Int
) raises -> Int:
    """Replace the Variant struct `node` — built into `arena` from index `mark`
    on, children first — with its unshredded form, dropping the shredded
    subtree. Returns the new struct's index."""
    var cols = unshredded_columns(arena, node)
    var top = _struct_like(arena.nodes[node])
    while len(arena.nodes) > mark:
        _ = arena.nodes.pop()
    top.children.append(arena.add(cols[0].copy()))
    top.children.append(arena.add(cols[1].copy()))
    return arena.add(top^)


# ── reading one row ────────────────────────────────────────────────────────


def variant_bytes_at(
    arena: ArrayArena, node: Int, row: Int
) raises -> Optional[Tuple[List[UInt8], List[UInt8]]]:
    """Row `row` of Variant column `node` as `(metadata, value)`, or None when
    the row is null. The column must be unshredded, as the reader returns."""
    ref s = arena.nodes[node]
    if row < 0 or row >= s.length:
        raise Error(String("parquet.variant: '", s.name, "' has no row ", row))
    var parts = _variant_parts(arena, node)
    if parts[2] >= 0:
        raise Error(
            String(
                "parquet.variant: '",
                s.name,
                "' is still shredded; use unshred_variant first",
            )
        )
    if not valid_at(s, row) or parts[1] < 0:
        return None
    ref va = arena.nodes[parts[1]]
    if not valid_at(va, row):
        return None
    ref ma = arena.nodes[parts[0]]
    var mr = binary_range(ma, row)
    var vr = binary_range(va, row)
    var mb = List[UInt8]()
    mb.extend(Span(ma.values)[mr[0] : mr[1]])
    var vb = List[UInt8]()
    vb.extend(Span(va.values)[vr[0] : vr[1]])
    return (mb^, vb^)


def variant_json_at(
    arena: ArrayArena, node: Int, row: Int
) raises -> Optional[String]:
    """Row `row` of Variant column `node` rendered as JSON, or None when the
    row is null."""
    var got = variant_bytes_at(arena, node, row)
    if not got:
        return None
    ref pair = got.value()
    return Variant(Span(pair[0]), Span(pair[1])).to_json()


# ── building a column ──────────────────────────────────────────────────────


struct VariantColumnBuilder(Defaultable, Movable):
    """Accumulates Variant rows into the struct `ParquetWriter` writes.

    ```mojo
    var b = VariantColumnBuilder()
    b.append_json('{"a": 1}')
    b.append_null()
    var arena = ArrayArena()
    var col = b^.finish(arena, "v")
    ```
    """

    var metadata: ArrayData
    var value: ArrayData
    var validity: List[UInt8]
    var length: Int
    var null_count: Int

    def __init__(out self):
        self.metadata = ArrayData(at(AT_BINARY), String("metadata"))
        self.metadata.nullable = False
        self.metadata.offsets.append(0)
        self.value = ArrayData(at(AT_BINARY), String("value"))
        self.value.nullable = False
        self.value.offsets.append(0)
        self.validity = List[UInt8]()
        self.length = 0
        self.null_count = 0

    def __init__(out self, *, deinit move: Self):
        self.metadata = move.metadata^
        self.value = move.value^
        self.validity = move.validity^
        self.length = move.length
        self.null_count = move.null_count

    def _row(mut self, valid: Bool):
        if not valid:
            if len(self.validity) == 0:
                bit_fill_valid(self.validity, self.length)
            self.null_count += 1
        if len(self.validity) > 0 or not valid:
            bit_set(self.validity, self.length, valid)
        self.length += 1
        self.metadata.length += 1
        self.value.length += 1
        self.metadata.offsets.append(Int32(len(self.metadata.values)))
        self.value.offsets.append(Int32(len(self.value.values)))

    def append(
        mut self, metadata: Span[UInt8, _], value: Span[UInt8, _]
    ) raises:
        """One already-encoded value; checked with `validate_variant`."""
        validate_variant(metadata, value)
        self.metadata.values.extend(metadata)
        self.value.values.extend(value)
        self._row(True)

    def append_json(mut self, text: StringSpan) raises:
        var b = VariantBuilder()
        var v = b.from_json(text)
        var m = b.metadata()
        self.metadata.values.extend(Span(m))
        self.value.values.extend(Span(v))
        self._row(True)

    def append_null(mut self):
        """A null row — the column itself is null here, not a Variant null."""
        self._row(False)

    def finish(deinit self, mut arena: ArrayArena, var name: String) -> Int:
        """Add the column to `arena` as a nullable Variant struct called
        `name`; return its index."""
        var m = arena.add(self.metadata^)
        var v = arena.add(self.value^)
        var t = at(AT_STRUCT)
        t.extension = String(VARIANT_EXTENSION)
        var top = ArrayData(t^, name^)
        top.nullable = True
        top.length = self.length
        top.null_count = self.null_count
        top.validity = self.validity^
        top.children.append(m)
        top.children.append(v)
        return arena.add(top^)


# ── what the writer checks ─────────────────────────────────────────────────


def _shape_error(arena: ArrayArena, node: Int, what: StringSpan) -> Error:
    return Error(
        String(
            "parquet.writer: shredded Variant field '",
            arena.nodes[node].name,
            "' ",
            what,
        )
    )


def _check_pair_shape(arena: ArrayArena, node: Int, depth: Int) raises:
    """Raise unless `node` — a shredded field or list element — is what the
    shredding spec makes it: a required group of an optional binary `value`
    and/or an optional `typed_value`, nothing else."""
    if depth > MAX_VARIANT_DEPTH:
        raise Error("parquet.writer: shredding nested too deeply")
    ref a = arena.nodes[node]
    if a.type.id != AT_STRUCT or a.nullable:
        raise _shape_error(arena, node, "must be a non-nullable struct")
    var v = child_named(arena, node, "value")
    var t = child_named(arena, node, "typed_value")
    var expected = (1 if v >= 0 else 0) + (1 if t >= 0 else 0)
    if expected == 0 or len(a.children) != expected:
        raise _shape_error(
            arena, node, "must hold 'value' and/or 'typed_value' and no more"
        )
    if v >= 0 and (
        not _is_binary(arena.nodes[v]) or not arena.nodes[v].nullable
    ):
        raise _shape_error(arena, node, "needs a nullable binary 'value'")
    if t >= 0:
        _check_typed_shape(arena, t, depth + 1)


def _check_typed_shape(arena: ArrayArena, t: Int, depth: Int) raises:
    """The groups under a `typed_value`: an object's fields and an array's
    element are each a `_check_pair_shape` group."""
    ref a = arena.nodes[t]
    if not a.nullable:
        raise _shape_error(arena, t, "must be nullable")
    if a.type.id == AT_STRUCT:
        if len(a.children) == 0:
            raise _shape_error(arena, t, "shreds no fields")
        for c in a.children:
            _check_pair_shape(arena, c, depth + 1)
    elif a.type.id == AT_LIST or a.type.id == AT_LARGE_LIST:
        if len(a.children) != 1:
            raise _shape_error(arena, t, "must have one element")
        _check_pair_shape(arena, a.children[0], depth + 1)


def check_variant_for_write(arena: ArrayArena, node: Int) raises:
    """Raise unless Variant struct `node` can be written as a Variant group:
    binary `metadata` that is never null and a binary `value`, or — shredded
    — those and a `typed_value` of the shape and types the shredding spec
    allows, nothing else. (`shred_variant` in `parquet.variant_shred` builds
    such a column.) Whether the rows keep the shredding rules is checked per
    row by `check_variant_values`."""
    ref a = arena.nodes[node]
    var parts = _variant_parts(arena, node)
    if parts[1] < 0:
        raise Error(
            String(
                "parquet.writer: Variant column '", a.name, "' has no 'value'"
            )
        )
    var expected = 3 if parts[2] >= 0 else 2
    if len(a.children) != expected:
        raise Error(
            String(
                "parquet.writer: Variant column '",
                a.name,
                "' has children other than 'metadata', 'value' and "
                + "'typed_value'",
            )
        )
    if arena.nodes[parts[0]].nullable:
        raise Error(
            String(
                "parquet.writer: 'metadata' of Variant column '",
                a.name,
                "' must not be nullable",
            )
        )
    if parts[2] >= 0:
        if not arena.nodes[parts[1]].nullable:
            raise Error(
                String(
                    "parquet.writer: 'value' of shredded Variant column '",
                    a.name,
                    "' must be nullable",
                )
            )
        try:
            _check_typed(arena, parts[2], 0)
            _check_typed_shape(arena, parts[2], 0)
        except e:
            raise Error(
                String("parquet.writer: Variant column '", a.name, "' — ", e)
            )


def _validate_shredded_rows(
    arena: ArrayArena,
    node: Int,
    parts: Tuple[Int, Int, Int],
    live: List[Bool],
) raises:
    """`_validate_rows` for a shredded Variant: each live row is put back
    together the way the reader will, which refuses what breaks the
    shredding rules (a value in both columns, a shredded field also in
    `value`, a non-object beside shredded fields), and the result is
    validated."""
    ref a = arena.nodes[node]
    ref ma = arena.nodes[parts[0]]
    var buf = List[UInt8]()
    for row in range(a.length):
        if len(live) > 0 and not live[row]:
            continue
        if not valid_at(a, row):
            continue
        if not valid_at(ma, row):
            raise Error(
                String(
                    "parquet.writer: Variant column '",
                    a.name,
                    "' has a null metadata in row ",
                    row,
                )
            )
        var mr = binary_range(ma, row)
        var mspan = Span(ma.values)[mr[0] : mr[1]]
        buf.clear()
        try:
            var meta = VariantMetadata(mspan)
            if not _rebuild(arena, parts[1], parts[2], row, meta, buf, 0):
                continue
            validate_variant(mspan, Span(buf))
        except e:
            raise Error(
                String(
                    "parquet.writer: Variant column '",
                    a.name,
                    "', row ",
                    row,
                    ": ",
                    e,
                )
            )


def _validate_rows(
    arena: ArrayArena, node: Int, live: List[Bool], depth: Int
) raises:
    """Check every Variant value under `node` in rows `live` marks (all rows
    when `live` is empty) — the rows whose ancestors are all present."""
    if depth > MAX_VARIANT_DEPTH:
        return
    ref a = arena.nodes[node]
    var kind = a.type.id
    if is_variant(a):
        var parts = _variant_parts(arena, node)
        if parts[2] >= 0:
            _validate_shredded_rows(arena, node, parts, live)
            return
        ref ma = arena.nodes[parts[0]]
        ref va = arena.nodes[parts[1]]
        for row in range(a.length):
            if len(live) > 0 and not live[row]:
                continue
            if not valid_at(a, row):
                continue
            if not valid_at(ma, row):
                raise Error(
                    String(
                        "parquet.writer: Variant column '",
                        a.name,
                        "' has a null metadata in row ",
                        row,
                    )
                )
            if not valid_at(va, row):
                continue
            var mr = binary_range(ma, row)
            var vr = binary_range(va, row)
            try:
                validate_variant(
                    Span(ma.values)[mr[0] : mr[1]],
                    Span(va.values)[vr[0] : vr[1]],
                )
            except e:
                raise Error(
                    String(
                        "parquet.writer: Variant column '",
                        a.name,
                        "', row ",
                        row,
                        ": ",
                        e,
                    )
                )
        return
    if kind == AT_STRUCT:
        var next = List[Bool](length=a.length, fill=True)
        for row in range(a.length):
            next[row] = (len(live) == 0 or live[row]) and valid_at(a, row)
        for c in a.children:
            _validate_rows(arena, c, next, depth + 1)
        return
    if kind == AT_LIST or kind == AT_MAP or kind == AT_LARGE_LIST:
        if len(a.children) == 0:
            return
        var child = a.children[0]
        var n = arena.nodes[child].length
        var next = List[Bool](length=n, fill=False)
        for row in range(a.length):
            if len(live) > 0 and not live[row]:
                continue
            if not valid_at(a, row):
                continue
            var lo: Int
            var hi: Int
            if kind == AT_LARGE_LIST:
                if row + 1 >= len(a.large_offsets):
                    continue
                lo = Int(a.large_offsets[row])
                hi = Int(a.large_offsets[row + 1])
            else:
                if row + 1 >= len(a.offsets):
                    continue
                lo = Int(a.offsets[row])
                hi = Int(a.offsets[row + 1])
            for j in range(max(lo, 0), min(hi, n)):
                next[j] = True
        _validate_rows(arena, child, next, depth + 1)


def _has_variant(arena: ArrayArena, node: Int, depth: Int) -> Bool:
    if depth > MAX_VARIANT_DEPTH:
        return False
    ref a = arena.nodes[node]
    if is_variant(a):
        return True
    for c in a.children:
        if _has_variant(arena, c, depth + 1):
            return True
    return False


def check_variant_values(arena: ArrayArena, roots: List[Int]) raises:
    """Validate the bytes of every present Variant value in the batch. A
    batch with no Variant column costs one walk of its type tree."""
    for r in roots:
        if _has_variant(arena, r, 0):
            _validate_rows(arena, r, List[Bool](), 0)
