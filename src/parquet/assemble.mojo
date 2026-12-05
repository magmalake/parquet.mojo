"""Dremel record assembly: definition and repetition levels back into Arrow.

Every leaf of a Parquet file carries, for each of its value slots, the
definition level (how deep the path to the value is actually present) and the
repetition level (at which level of nesting the value repeats). Those two
numbers are enough to rebuild the whole nested structure, and that is what
`build_field` does — one Arrow array per Arrow field, recursively.

The key idea is a *presence threshold*. A field is asked to build only the
slots whose definition level is at least `require_def`, which its parent sets:

* the root asks for `require_def = 0`, so every slot is a row;
* a `LIST` or `MAP` asks its child for `require_def = elem_def_level`, the
  definition level at which the repeated group actually has an entry — so the
  child array comes back already containing exactly the list's elements, with
  the empty and null containers dropped;
* a `STRUCT` passes its own threshold straight through, because a struct does
  not change granularity.

Levels come from the field's first descendant leaf. Every leaf under a field
agrees about the levels at and above that field, so any one of them will do —
which is what makes it possible to build a struct's children independently and
still have them line up.
"""

from arrow_mlake.arrow import (
    AT_BINARY,
    AT_BOOL,
    AT_DECIMAL128,
    AT_LIST,
    AT_MAP,
    AT_STRUCT,
    AT_TIMESTAMP,
    AT_UTF8,
    ArrayArena,
    ArrayData,
    bit_fill_valid,
    bit_set,
)
from parquet.convert import append_null, append_value
from parquet.encoding import (
    MAX_ARROW_VAR_BYTES,
    PK_BOOL,
    PK_FIXED,
    PK_VAR,
)
from parquet.page import ColumnData, copy_mask_bits
from parquet.schema import LeafColumn, ParquetSchema
from parquet.variant import VARIANT_EXTENSION
from parquet.variant_arrow import replace_with_unshredded
from std.memory import unsafe_memcpy
from thrift import Type


@fieldwise_init
struct LeafSlice(Copyable, Defaultable, Movable):
    """The slot range of one leaf that a batch covers, and where its values
    start in the chunk's value buffer."""

    var s0: Int
    var s1: Int
    var v0: Int

    def __init__(out self):
        self.s0 = 0
        self.s1 = 0
        self.v0 = 0


def first_leaf(s: ParquetSchema, fi: Int) raises -> Int:
    """The first descendant leaf of Arrow field `fi` — its level source."""
    return first_included_leaf(s, fi, List[Bool]())


def first_included_leaf(
    s: ParquetSchema, fi: Int, include: List[Bool]
) raises -> Int:
    """`first_leaf`, restricted to the fields `include` selects.

    A pruned read skips whole sub-trees, so the level source of a struct can no
    longer be its first child: it has to be the first child actually being
    built. Every leaf under a field agrees about the levels at and above that
    field, so any included one will do.
    """
    var lf = _first_included_leaf(s, fi, include)
    if lf < 0:
        raise Error(
            String(
                "parquet.assemble: field '",
                s.fields[fi].name,
                "' has no leaf under it",
            )
        )
    return lf


def _first_included_leaf(s: ParquetSchema, fi: Int, include: List[Bool]) -> Int:
    if len(include) > 0 and not include[fi]:
        return -1
    if s.fields[fi].leaf >= 0:
        return s.fields[fi].leaf
    ref kids = s.fields[fi].children
    if len(kids) == 0:
        return -1
    for k in range(len(kids)):
        var got = _first_included_leaf(s, kids[k], include)
        if got >= 0:
            return got
    return -1


def build_field(
    s: ParquetSchema,
    fi: Int,
    require_def: Int,
    chunks: List[ColumnData],
    slices: List[LeafSlice],
    mut arena: ArrayArena,
    include: List[Bool],
) raises -> Int:
    """Build the Arrow array for field `fi`; return its index in `arena`.

    `include`, when it is not empty, is one flag per entry of `s.fields`: a
    struct builds only the children it selects, so a projection that wants
    `a.b` and nothing else decodes exactly the leaves under `a.b`. A list and
    a map always build their element (and a map its key), because their
    offsets mean nothing without one.
    """
    var lf = first_included_leaf(s, fi, include)
    var kind = s.fields[fi].type.id

    if s.fields[fi].leaf >= 0:
        return _build_leaf(s, fi, require_def, chunks, slices, arena)
    if kind == AT_LIST or kind == AT_MAP:
        return _build_list(
            s, fi, require_def, chunks, slices, arena, lf, include
        )
    if kind == AT_STRUCT:
        if s.fields[fi].type.extension == VARIANT_EXTENSION:
            return _build_variant(
                s, fi, require_def, chunks, slices, arena, lf, include
            )
        return _build_struct(
            s, fi, require_def, chunks, slices, arena, lf, include
        )
    raise Error(
        String(
            "parquet.assemble: field '",
            s.fields[fi].name,
            "' has no leaf and is not a list, map or struct",
        )
    )


def _mark(mut a: ArrayData, i: Int, valid: Bool):
    """Record the validity of slot `i`, building the bitmap only if needed."""
    if valid:
        if len(a.validity):
            bit_set(a.validity, i, True)
        return
    if len(a.validity) == 0 and i > 0:
        bit_fill_valid(a.validity, i)
    bit_set(a.validity, i, False)
    a.null_count += 1


def _new_array(s: ParquetSchema, fi: Int) -> ArrayData:
    var a = ArrayData(s.fields[fi].type.copy(), s.fields[fi].name.copy())
    a.nullable = s.fields[fi].nullable
    a.field_id = s.fields[fi].field_id
    return a^


def _build_leaf(
    s: ParquetSchema,
    fi: Int,
    require_def: Int,
    chunks: List[ColumnData],
    slices: List[LeafSlice],
    mut arena: ArrayArena,
) raises -> Int:
    var lf = s.fields[fi].leaf
    ref cd = chunks[lf]
    ref sl = slices[lf]
    ref leaf = s.leaves[lf]
    var max_def = leaf.max_def
    var out = _new_array(s, fi)
    if require_def == 0 or (cd.all_present and max_def >= require_def):
        # Every slot in the range becomes a row, so the array can be built one
        # buffer at a time rather than one row at a time.
        if _fill_leaf[False](
            out, leaf, cd, sl.s0, sl.v0, sl.s1 - sl.s0, max_def, 0
        ):
            return arena.add(out^)
    elif max_def >= require_def:
        # A list or map element: only the slots at or above the element's
        # definition level become rows — the rest are containers that are null
        # or empty — but the slots that are left still go buffer at a time,
        # with the filter folded into the same two passes.
        if _fill_leaf[True](
            out, leaf, cd, sl.s0, sl.v0, sl.s1 - sl.s0, max_def, require_def
        ):
            return arena.add(out^)
    var vi = sl.v0
    for i in range(sl.s0, sl.s1):
        var d = cd.def_at(i, max_def)
        var present = d == max_def
        if d >= require_def:
            _mark(out, out.length, present)
            if present:
                append_value(out, leaf, cd.values, vi)
            else:
                append_null(out, leaf)
        if present:
            vi += 1
    if out.null_count == 0:
        out.validity.clear()
    return arena.add(out^)


def _fill_leaf[
    filtered: Bool
](
    mut out: ArrayData,
    leaf: LeafColumn,
    cd: ColumnData,
    s0: Int,
    v0: Int,
    n: Int,
    max_def: Int,
    require_def: Int,
) raises -> Bool:
    """Build a leaf array from `n` consecutive slots in one pass per buffer.

    With `filtered = False` the caller has established that every one of those
    slots becomes a row, so the only question left per slot is whether it holds
    a value. With `filtered = True` — a list's or a map's element — a slot
    becomes a row only when its definition level reaches `require_def`, and the
    slots below it are containers that are null or empty. Either way the
    validity bitmap is one pass over the definition levels and the values are
    one pass over the value buffer, instead of a call to `append_value` per row.

    The filter never skips a value: `require_def <= max_def` is the caller's
    precondition (and re-checked here), so every slot at `max_def` — every slot
    that consumed a value — is also a slot that becomes a row.

    Returns `False` — leaving `out` untouched — when the Arrow bytes are not
    the Parquet bytes: a decimal, an `INT96` timestamp, or a narrow integer
    carried in a wider physical type. Those still go value by value.
    """
    if n < 0:
        return False
    comptime if filtered:
        if require_def > max_def:
            return False
    var id = out.type.id
    if id == AT_DECIMAL128:
        return False
    if id == AT_TIMESTAMP and leaf.physical == Type.INT96.value:
        return False
    ref vals = cd.values
    var w = out.type.fixed_width()
    var var_len = id == AT_UTF8 or id == AT_BINARY
    if var_len:
        if vals.kind != PK_VAR:
            return False
    elif id == AT_BOOL:
        if vals.kind != PK_BOOL:
            return False
    elif w == 0 or vals.kind != PK_FIXED or vals.width != w:
        return False

    # ── validity ──────────────────────────────────────────────────────────
    # `rows` is the output length: `n` unless the filter drops slots, in which
    # case the bitmap is written at the *row* index `m`, not the slot index.
    #
    # `packed` is the case the chunk decoded its definition levels *as* a
    # bitmap — `max_def == 1`, `max_rep == 0`, so a level is a bit. The
    # validity buffer is then a shifted copy of a byte range and the null count
    # is a popcount, instead of a pass over `n` levels. A filtered leaf is
    # never packed (it sits under a list, so its leaf repeats), which is why
    # the flag folds away at compile time there.
    var dense = cd.all_present
    var present = n
    var rows = n
    var packed = cd.masked()
    comptime if filtered:
        packed = False
    if not dense and packed:
        if s0 + n > cd.num_slots:
            return False
        out.validity.resize((n + 7) // 8, 0)
        present = copy_mask_bits(cd.mask, s0, out.validity, n)
    elif not dense:
        if s0 + n > len(cd.defs):
            return False
        var defs = cd.defs.unsafe_ptr()
        out.validity.resize((n + 7) // 8, 0)
        var vb = out.validity.unsafe_ptr()
        var byte = UInt8(0)
        present = 0
        var m = 0
        for k in range(n):
            var d = Int(defs.unsafe_load(s0 + k))
            comptime if filtered:
                if d < require_def:
                    continue
            if d == max_def:
                byte |= UInt8(1) << UInt8(m & 7)
                present += 1
            if (m & 7) == 7:
                vb.unsafe_store(m >> 3, byte)
                byte = 0
            m += 1
        if (m & 7) != 0:
            vb.unsafe_store(m >> 3, byte)
        rows = m
        comptime if filtered:
            out.validity.resize((rows + 7) // 8, 0)
    out.length = rows
    out.null_count = rows - present
    if out.null_count == 0:
        out.validity.clear()
        dense = True
        packed = False

    # ── values ────────────────────────────────────────────────────────────
    if var_len:
        if v0 + present + 1 > len(vals.offsets):
            raise Error(_short_values(leaf))
        var voff = vals.offsets.unsafe_ptr()
        var base = voff.unsafe_load(v0)
        var last = voff.unsafe_load(v0 + present)
        if last - base > MAX_ARROW_VAR_BYTES:
            raise _too_wide_for_arrow(leaf, last - base)
        out.values.extend(Span(vals.bytes)[base:last])
        out.offsets.resize(rows + 1, 0)
        var ooff = out.offsets.unsafe_ptr()
        if dense:
            for k in range(rows + 1):
                ooff.unsafe_store(k, Int32(voff.unsafe_load(v0 + k) - base))
        elif packed:
            # Presence is the validity buffer this call just built, so the
            # offsets come off one bit per slot rather than one `UInt16`.
            var vb = out.validity.unsafe_ptr()
            var vi = v0
            var run = 0
            for k in range(rows):
                ooff.unsafe_store(k, Int32(run))
                if ((vb.unsafe_load(k >> 3) >> UInt8(k & 7)) & 1) == 1:
                    run += Int(voff.unsafe_load(vi + 1)) - Int(
                        voff.unsafe_load(vi)
                    )
                    vi += 1
            ooff.unsafe_store(rows, Int32(run))
        else:
            var defs = cd.defs.unsafe_ptr()
            var vi = v0
            var run = 0
            var m = 0
            for k in range(n):
                var d = Int(defs.unsafe_load(s0 + k))
                comptime if filtered:
                    if d < require_def:
                        continue
                ooff.unsafe_store(m, Int32(run))
                if d == max_def:
                    run += Int(voff.unsafe_load(vi + 1)) - Int(
                        voff.unsafe_load(vi)
                    )
                    vi += 1
                m += 1
            ooff.unsafe_store(rows, Int32(run))
        return True

    if id == AT_BOOL:
        out.values.resize((rows + 7) // 8, 0)
        var vp = out.values.unsafe_ptr()
        var byte = UInt8(0)
        var vi = v0
        if dense:
            for k in range(rows):
                if vals.bool_at(v0 + k):
                    byte |= UInt8(1) << UInt8(k & 7)
                if (k & 7) == 7:
                    vp.unsafe_store(k >> 3, byte)
                    byte = 0
        elif packed:
            var vb = out.validity.unsafe_ptr()
            for k in range(rows):
                if ((vb.unsafe_load(k >> 3) >> UInt8(k & 7)) & 1) == 1:
                    if vals.bool_at(vi):
                        byte |= UInt8(1) << UInt8(k & 7)
                    vi += 1
                if (k & 7) == 7:
                    vp.unsafe_store(k >> 3, byte)
                    byte = 0
        else:
            var defs = cd.defs.unsafe_ptr()
            var m = 0
            for k in range(n):
                var d = Int(defs.unsafe_load(s0 + k))
                comptime if filtered:
                    if d < require_def:
                        continue
                if d == max_def:
                    if vals.bool_at(vi):
                        byte |= UInt8(1) << UInt8(m & 7)
                    vi += 1
                if (m & 7) == 7:
                    vp.unsafe_store(m >> 3, byte)
                    byte = 0
                m += 1
        if (rows & 7) != 0:
            vp.unsafe_store(rows >> 3, byte)
        return True

    if (v0 + present) * w > len(vals.bytes):
        raise Error(_short_values(leaf))
    if dense:
        out.values.extend(Span(vals.bytes)[v0 * w : (v0 + rows) * w])
        return True
    out.values.resize(rows * w, 0)
    var dst = out.values.unsafe_ptr()
    var src = vals.bytes.unsafe_ptr()
    if packed:
        # Spacing by *runs* rather than by slot. parquet-cpp's
        # `SpacedExpandRightward` (`arrow/util/spaced_internal.h:66`) walks a
        # set-bit-run reader and moves each run with one `memmove`; arrow-rs's
        # `ValuesBuffer::pad_nulls` (`record_reader/buffer.rs:66`) is the same
        # design over `iter_set_bits_rev`. At the null rates real data has, a
        # run is a hundred values or more, so a chunk's 25,000 per-slot
        # branches become a couple of hundred copies — and each copy is
        # contiguous on both sides, which the per-slot loop never was.
        #
        # Forwards, not backwards: both references expand a buffer in place
        # and have to walk from the end to avoid overwriting what they have
        # not moved yet. `out.values` is a separate buffer, so the runs can go
        # in the order the bitmap gives them.
        var vb = out.validity.unsafe_ptr()
        var vb8 = vb.unsafe_bitcast[UInt64]()
        var vi = v0
        var start = -1
        var nbytes = rows >> 3
        var b = 0
        while b < nbytes:
            # Eight bytes of "all valid" at a time: the overwhelmingly common
            # shape, and the whole reason this is cheaper than a bit test.
            if (b & 7) == 0 and b + 8 <= nbytes:
                if vb8.unsafe_load[alignment=1](b >> 3) == UInt64.MAX:
                    if start < 0:
                        start = b << 3
                    b += 8
                    continue
            var byte = vb.unsafe_load(b)
            if byte == 0xFF:
                if start < 0:
                    start = b << 3
                b += 1
                continue
            if byte == 0:
                if start >= 0:
                    var cnt = (b << 3) - start
                    unsafe_memcpy(
                        dest=dst.unsafe_offset(start * w),
                        src=src.unsafe_offset(vi * w),
                        count=cnt * w,
                    )
                    vi += cnt
                    start = -1
                b += 1
                continue
            for j in range(8):
                if ((byte >> UInt8(j)) & 1) == 1:
                    if start < 0:
                        start = (b << 3) + j
                elif start >= 0:
                    var cnt = (b << 3) + j - start
                    unsafe_memcpy(
                        dest=dst.unsafe_offset(start * w),
                        src=src.unsafe_offset(vi * w),
                        count=cnt * w,
                    )
                    vi += cnt
                    start = -1
            b += 1
        for k in range(nbytes << 3, rows):
            if ((vb.unsafe_load(k >> 3) >> UInt8(k & 7)) & 1) == 1:
                if start < 0:
                    start = k
            elif start >= 0:
                var cnt = k - start
                unsafe_memcpy(
                    dest=dst.unsafe_offset(start * w),
                    src=src.unsafe_offset(vi * w),
                    count=cnt * w,
                )
                vi += cnt
                start = -1
        if start >= 0:
            var cnt = rows - start
            unsafe_memcpy(
                dest=dst.unsafe_offset(start * w),
                src=src.unsafe_offset(vi * w),
                count=cnt * w,
            )
        return True
    var defs = cd.defs.unsafe_ptr()
    var vi = v0
    var m = 0
    if w == 8:
        var d8 = dst.unsafe_bitcast[UInt64]()
        var s8 = src.unsafe_bitcast[UInt64]()
        for k in range(n):
            var d = Int(defs.unsafe_load(s0 + k))
            comptime if filtered:
                if d < require_def:
                    continue
            if d == max_def:
                d8.unsafe_store(m, s8.unsafe_load[alignment=1](vi))
                vi += 1
            m += 1
    elif w == 4:
        var d4 = dst.unsafe_bitcast[UInt32]()
        var s4 = src.unsafe_bitcast[UInt32]()
        for k in range(n):
            var d = Int(defs.unsafe_load(s0 + k))
            comptime if filtered:
                if d < require_def:
                    continue
            if d == max_def:
                d4.unsafe_store(m, s4.unsafe_load[alignment=1](vi))
                vi += 1
            m += 1
    else:
        for k in range(n):
            var d = Int(defs.unsafe_load(s0 + k))
            comptime if filtered:
                if d < require_def:
                    continue
            if d == max_def:
                for b in range(w):
                    dst.unsafe_store(m * w + b, src.unsafe_load(vi * w + b))
                vi += 1
            m += 1
    return True


def _short_levels(s: ParquetSchema, fi: Int, which: StringSpan) -> String:
    return String(
        "parquet.assemble: list '",
        s.fields[fi].name,
        "' asks for ",
        which,
        " levels past the end of the decoded chunk",
    )


def _too_wide_for_arrow(leaf: LeafColumn, bytes: Int) -> Error:
    """A batch whose value bytes an Arrow 32-bit offset cannot address.

    The reader cuts a batch short before this happens (`_arrow_batch_end`),
    so reaching it means a *single row* holds more than 2 GiB of `BYTE_ARRAY`
    data and there is no split point that would help. Assembly is where it is
    caught rather than where it is prevented, because this is the boundary the
    limit belongs to: the physical buffer behind it is 64-bit and holds the
    whole chunk quite happily.
    """
    return Error(
        String(
            "parquet.assemble: one row of column '",
            leaf.dotted(),
            "' holds ",
            bytes,
            (
                " bytes of BYTE_ARRAY data, past the 2 GiB an Arrow 32-bit"
                " offset can address — no batch boundary can split a single"
                " row, so this column needs 64-bit offsets (large_binary),"
                " which parquet.mojo does not have"
            ),
        )
    )


def _short_values(leaf: LeafColumn) -> String:
    return String(
        "parquet.assemble: column '",
        leaf.dotted(),
        "' has fewer values than its definition levels call for",
    )


# `_build_struct` and `_build_list` are inlined into `build_field`, so the only
# recursion left is `build_field` calling itself. This works around a code
# generation bug in Mojo 1.3.0.dev2026111805: in a build with two or more
# `@export` functions (morca's liblake, iceberg's carrow-scan-lib) at -O1 and
# above, a function that several exports reach is compiled in a module of its
# own, and if it is there in a cycle of two or more functions that nothing
# else in that module calls (build_field -> _build_list -> build_field), and
# the cycle uses a constant LLVM keeps private (a switch table, say), no
# function of the cycle is emitted. The library then fails to link (macOS) or
# to load (Linux) with `build_field` undefined. A function that calls only
# itself is emitted. Remove both `@always_inline`s once the pinned compiler
# emits such a cycle; iceberg's carrow-scan-lib linking without them is the
# check.
@always_inline
def _build_struct(
    s: ParquetSchema,
    fi: Int,
    require_def: Int,
    chunks: List[ColumnData],
    slices: List[LeafSlice],
    mut arena: ArrayArena,
    lf: Int,
    include: List[Bool],
) raises -> Int:
    var kids = List[Int]()
    var child_fields = s.fields[fi].children.copy()
    for c in child_fields:
        if len(include) > 0 and not include[c]:
            continue
        kids.append(
            build_field(s, c, require_def, chunks, slices, arena, include)
        )
    ref cd = chunks[lf]
    ref sl = slices[lf]
    var def_level = s.fields[fi].def_level
    var rep_level = s.fields[fi].rep_level
    var out = _new_array(s, fi)
    var leaf_max_def = s.leaves[lf].max_def
    for i in range(sl.s0, sl.s1):
        var d = cd.def_at(i, leaf_max_def)
        var r = cd.rep_at(i)
        if d >= require_def and r <= rep_level:
            _mark(out, out.length, d >= def_level)
            out.length += 1
    if out.null_count == 0:
        out.validity.clear()
    for k in kids:
        if arena.nodes[k].length != out.length:
            raise Error(
                String(
                    "parquet.assemble: struct '",
                    s.fields[fi].name,
                    "' has ",
                    out.length,
                    " row(s) but child '",
                    arena.nodes[k].name,
                    "' has ",
                    arena.nodes[k].length,
                )
            )
    out.children = kids^
    return arena.add(out^)


def _has_child(s: ParquetSchema, fi: Int, name: StringSpan) -> Bool:
    ref kids = s.fields[fi].children
    for k in range(len(kids)):
        if s.fields[kids[k]].name == name:
            return True
    return False


# Inlined for the reason given above `_build_struct`.
@always_inline
def _build_variant(
    s: ParquetSchema,
    fi: Int,
    require_def: Int,
    chunks: List[ColumnData],
    slices: List[LeafSlice],
    mut arena: ArrayArena,
    lf: Int,
    include: List[Bool],
) raises -> Int:
    """A Variant group: the struct of its children, and if it is shredded,
    that struct put back together into a plain `metadata`/`value` pair.

    The reader always selects a Variant group whole (see
    `ParquetReader.select_fields`), so every child is here to rebuild from.
    """
    if not _has_child(s, fi, "typed_value"):
        return _build_struct(
            s, fi, require_def, chunks, slices, arena, lf, include
        )
    var mark = len(arena.nodes)
    var built = _build_struct(
        s, fi, require_def, chunks, slices, arena, lf, List[Bool]()
    )
    return replace_with_unshredded(arena, built, mark)


# Inlined for the reason given above `_build_struct`.
@always_inline
def _build_list(
    s: ParquetSchema,
    fi: Int,
    require_def: Int,
    chunks: List[ColumnData],
    slices: List[LeafSlice],
    mut arena: ArrayArena,
    lf: Int,
    include: List[Bool],
) raises -> Int:
    var elem_def = s.fields[fi].elem_def_level
    var child = build_field(
        s, s.fields[fi].children[0], elem_def, chunks, slices, arena, include
    )
    ref cd = chunks[lf]
    ref sl = slices[lf]
    var rep_level = s.fields[fi].rep_level
    var elem_rep = s.fields[fi].elem_rep_level
    var def_level = s.fields[fi].def_level
    var out = _new_array(s, fi)
    var leaf_max_def = s.leaves[lf].max_def
    var n = sl.s1 - sl.s0
    if n < 0:
        n = 0

    # A slot starts at most one row, so `n` bounds both buffers: size them once
    # and trim at the end, instead of appending an offset and growing the
    # validity bitmap a byte at a time per row.
    out.offsets.resize(n + 1, 0)
    out.validity.resize((n + 7) // 8, 0)
    var ooff = out.offsets.unsafe_ptr()
    var vb = out.validity.unsafe_ptr()

    # The level lookups are hoisted out of the loop: `all_present` and whether
    # the chunk has repetition levels at all are properties of the chunk, not
    # of the slot.
    var all_present = cd.all_present
    if not all_present and sl.s1 > len(cd.defs):
        raise Error(_short_levels(s, fi, "definition"))
    var has_reps = len(cd.reps) > 0
    if has_reps and sl.s1 > len(cd.reps):
        raise Error(_short_levels(s, fi, "repetition"))
    var defs = cd.defs.unsafe_ptr()
    var reps = cd.reps.unsafe_ptr()

    var byte = UInt8(0)
    var rows = 0
    var present = 0
    var elems = 0
    for i in range(sl.s0, sl.s1):
        var d = leaf_max_def if all_present else Int(defs.unsafe_load(i))
        var r = Int(reps.unsafe_load(i)) if has_reps else 0
        if d < require_def:
            continue
        if r <= rep_level:
            # `elems` is the element count so far, which is exactly where this
            # row starts — and where the previous one ended.
            ooff.unsafe_store(rows, Int32(elems))
            if d >= def_level:
                byte |= UInt8(1) << UInt8(rows & 7)
                present += 1
            if (rows & 7) == 7:
                vb.unsafe_store(rows >> 3, byte)
                byte = 0
            rows += 1
        elif rows == 0:
            raise Error(
                String(
                    "parquet.assemble: list '",
                    s.fields[fi].name,
                    "' starts with repetition level ",
                    r,
                    ", which continues a list that never began",
                )
            )
        if d >= elem_def and r <= elem_rep:
            elems += 1
    if (rows & 7) != 0:
        vb.unsafe_store(rows >> 3, byte)
    ooff.unsafe_store(rows, Int32(elems))
    out.offsets.resize(rows + 1, 0)
    out.validity.resize((rows + 7) // 8, 0)
    out.length = rows
    out.null_count = rows - present
    if out.null_count == 0:
        out.validity.clear()
    if arena.nodes[child].length != elems:
        raise Error(
            String(
                "parquet.assemble: list '",
                s.fields[fi].name,
                "' counted ",
                elems,
                " element(s) but its child array has ",
                arena.nodes[child].length,
            )
        )
    out.children.append(child)
    return arena.add(out^)
