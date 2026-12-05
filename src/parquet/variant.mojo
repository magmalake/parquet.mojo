"""The Variant binary encoding: decode, inspect, render as JSON, and build.

A Parquet `VARIANT` column is a group of two binaries, `metadata` and `value`,
laid out as the Parquet "Variant Binary Encoding" specification says
(parquet-format `VariantEncoding.md`):

* `metadata` is a header byte (version 1, a sorted flag and an offset width),
  a dictionary size, `size + 1` offsets and the UTF-8 bytes of every key that
  any object in the value uses.
* `value` is one header byte — a two-bit basic type (primitive, short string,
  object, array) and six bits that depend on it — followed by the value data.
  Objects and arrays hold their elements by offset, objects with a field id
  into the metadata dictionary for each element.

```mojo
from parquet.variant import Variant, variant_from_json

var enc = variant_from_json('{"a": [1, 2.5, "x"], "b": null}')
var v = Variant(Span(enc[0]), Span(enc[1]))
print(v.get("a[2]").value().to_json())   # "x"
print(v.to_json())                        # {"a":[1,2.5,"x"],"b":null}
```

Everything that comes from a file is untrusted: every length, offset and field
id is checked against the bytes actually there before it is followed, and a
value nested more than `MAX_VARIANT_DEPTH` levels deep is refused, so malformed
bytes raise an `Error` and never read out of range. `Variant(...)` checks the
outermost value; `validate()` walks the whole tree.

The builder side writes values into a `List[UInt8]` with the `encode_*`
functions, objects and arrays from already-encoded children, and
`VariantBuilder` keeps the metadata dictionary the objects' field ids point
into. `variant_from_json` does all of it from JSON text.
"""

from std.math import isinf, isnan
from std.memory import bitcast

comptime VARIANT_EXTENSION = "arrow.parquet.variant"
"""The Arrow canonical extension name of a Variant column — a struct of a
`metadata` and a `value` binary."""

comptime MAX_VARIANT_DEPTH = 512
"""How deep objects and arrays may nest before a value is refused."""

# Basic types: the low two bits of a value's header byte.
comptime VB_PRIMITIVE = 0
comptime VB_SHORT_STRING = 1
comptime VB_OBJECT = 2
comptime VB_ARRAY = 3

# Primitive type ids — and, with `VT_OBJECT`/`VT_ARRAY`, what `type_id()`
# returns. A short string reports `VT_STRING`.
comptime VT_NULL = 0
comptime VT_TRUE = 1
comptime VT_FALSE = 2
comptime VT_INT8 = 3
comptime VT_INT16 = 4
comptime VT_INT32 = 5
comptime VT_INT64 = 6
comptime VT_DOUBLE = 7
comptime VT_DECIMAL4 = 8
comptime VT_DECIMAL8 = 9
comptime VT_DECIMAL16 = 10
comptime VT_DATE = 11
comptime VT_TIMESTAMP = 12
"""Microseconds since the epoch, UTC-adjusted."""
comptime VT_TIMESTAMP_NTZ = 13
"""Microseconds since the epoch, no time zone."""
comptime VT_FLOAT = 14
comptime VT_BINARY = 15
comptime VT_STRING = 16
comptime VT_TIME_NTZ = 17
"""Microseconds since midnight, no time zone."""
comptime VT_TIMESTAMP_NANOS = 18
comptime VT_TIMESTAMP_NTZ_NANOS = 19
comptime VT_UUID = 20
comptime VT_OBJECT = 64
comptime VT_ARRAY = 65

comptime _MAX_DECIMAL_SCALE = 38


def variant_type_name(type_id: Int) -> String:
    """A short name for a `VT_*` type id."""
    if type_id == VT_NULL:
        return "null"
    if type_id == VT_TRUE or type_id == VT_FALSE:
        return "boolean"
    if type_id == VT_INT8:
        return "int8"
    if type_id == VT_INT16:
        return "int16"
    if type_id == VT_INT32:
        return "int32"
    if type_id == VT_INT64:
        return "int64"
    if type_id == VT_DOUBLE:
        return "double"
    if type_id == VT_DECIMAL4:
        return "decimal4"
    if type_id == VT_DECIMAL8:
        return "decimal8"
    if type_id == VT_DECIMAL16:
        return "decimal16"
    if type_id == VT_DATE:
        return "date"
    if type_id == VT_TIMESTAMP:
        return "timestamp"
    if type_id == VT_TIMESTAMP_NTZ:
        return "timestamp_ntz"
    if type_id == VT_FLOAT:
        return "float"
    if type_id == VT_BINARY:
        return "binary"
    if type_id == VT_STRING:
        return "string"
    if type_id == VT_TIME_NTZ:
        return "time"
    if type_id == VT_TIMESTAMP_NANOS:
        return "timestamp_nanos"
    if type_id == VT_TIMESTAMP_NTZ_NANOS:
        return "timestamp_ntz_nanos"
    if type_id == VT_UUID:
        return "uuid"
    if type_id == VT_OBJECT:
        return "object"
    if type_id == VT_ARRAY:
        return "array"
    return String("unknown(", type_id, ")")


# ── little-endian reads, every one bounds-checked ─────────────────────────


def _need(b: Span[UInt8, _], at: Int, n: Int, what: StringSpan) raises:
    if at < 0 or n < 0 or at + n > len(b):
        raise Error(
            String(
                "parquet.variant: ",
                what,
                " needs ",
                n,
                " byte(s) at offset ",
                at,
                " but only ",
                len(b),
                " are there",
            )
        )


def _le(b: Span[UInt8, _], at: Int, n: Int, what: StringSpan) raises -> Int:
    """An unsigned little-endian integer of `n` (1 to 4) bytes."""
    _need(b, at, n, what)
    var v = 0
    for k in range(n):
        v |= Int(b[at + k]) << (8 * k)
    return v


def _le_u64(
    b: Span[UInt8, _], at: Int, n: Int, what: StringSpan
) raises -> UInt64:
    _need(b, at, n, what)
    var v = UInt64(0)
    for k in range(n):
        v |= UInt64(b[at + k]) << UInt64(8 * k)
    return v


def _primitive_size(b: Span[UInt8, _], at: Int, id: Int) raises -> Int:
    """Bytes the primitive of type `id` whose header is at `at` occupies,
    header included."""
    if id == VT_NULL or id == VT_TRUE or id == VT_FALSE:
        return 1
    if id == VT_INT8:
        return 2
    if id == VT_INT16:
        return 3
    if id == VT_INT32 or id == VT_DATE or id == VT_FLOAT:
        return 5
    if (
        id == VT_INT64
        or id == VT_DOUBLE
        or id == VT_TIMESTAMP
        or id == VT_TIMESTAMP_NTZ
        or id == VT_TIME_NTZ
        or id == VT_TIMESTAMP_NANOS
        or id == VT_TIMESTAMP_NTZ_NANOS
    ):
        return 9
    if id == VT_DECIMAL4:
        return 6
    if id == VT_DECIMAL8:
        return 10
    if id == VT_DECIMAL16:
        return 18
    if id == VT_UUID:
        return 17
    if id == VT_BINARY or id == VT_STRING:
        var n = _le(b, at + 1, 4, "a binary or string length")
        return 5 + n
    raise Error(
        String("parquet.variant: unknown primitive type id ", id, " in a value")
    )


struct _Container(Copyable, Movable):
    """The parsed header of an object or array: where its parts start."""

    var count: Int
    var id_size: Int
    var offset_size: Int
    var ids_at: Int
    var offsets_at: Int
    var data_at: Int
    var size: Int
    """Total bytes of the object or array, header included."""

    def __init__(out self):
        self.count = 0
        self.id_size = 0
        self.offset_size = 0
        self.ids_at = 0
        self.offsets_at = 0
        self.data_at = 0
        self.size = 0

    def __init__(out self, *, copy: Self):
        self.count = copy.count
        self.id_size = copy.id_size
        self.offset_size = copy.offset_size
        self.ids_at = copy.ids_at
        self.offsets_at = copy.offsets_at
        self.data_at = copy.data_at
        self.size = copy.size

    def __init__(out self, *, deinit move: Self):
        self.count = move.count
        self.id_size = move.id_size
        self.offset_size = move.offset_size
        self.ids_at = move.ids_at
        self.offsets_at = move.offsets_at
        self.data_at = move.data_at
        self.size = move.size


def _container(b: Span[UInt8, _]) raises -> _Container:
    """Parse the header of the object or array at the start of `b`."""
    _need(b, 0, 1, "a value header")
    var basic = Int(b[0] & 0x3)
    var h = Int(b[0] >> 2)
    var c = _Container()
    var large: Bool
    if basic == VB_OBJECT:
        c.offset_size = (h & 0x3) + 1
        c.id_size = ((h >> 2) & 0x3) + 1
        large = ((h >> 4) & 1) == 1
    elif basic == VB_ARRAY:
        c.offset_size = (h & 0x3) + 1
        c.id_size = 0
        large = ((h >> 2) & 1) == 1
    else:
        raise Error("parquet.variant: not an object or an array")
    var count_size = 4 if large else 1
    c.count = _le(b, 1, count_size, "an element count")
    c.ids_at = 1 + count_size
    c.offsets_at = c.ids_at + c.count * c.id_size
    c.data_at = c.offsets_at + (c.count + 1) * c.offset_size
    # Everything up to the data must be there before any of it is read; that
    # also bounds `count` by the bytes actually present.
    _need(b, 0, c.data_at, "an object or array header")
    var total = _le(
        b,
        c.offsets_at + c.count * c.offset_size,
        c.offset_size,
        "the last element offset",
    )
    c.size = c.data_at + total
    _need(b, 0, c.size, "an object or array")
    return c^


def _value_size(b: Span[UInt8, _]) raises -> Int:
    """Bytes the value at the start of `b` occupies; raises if `b` is short."""
    _need(b, 0, 1, "a value header")
    var basic = Int(b[0] & 0x3)
    var h = Int(b[0] >> 2)
    var n: Int
    if basic == VB_PRIMITIVE:
        n = _primitive_size(b, 0, h)
    elif basic == VB_SHORT_STRING:
        n = 1 + h
    else:
        n = _container(b).size
    _need(b, 0, n, "a value")
    return n


def _utf8(b: Span[UInt8, _], what: StringSpan) raises -> String:
    try:
        return String(StringSpan(from_utf8=b))
    except:
        raise Error(String("parquet.variant: ", what, " is not valid UTF-8"))


def _compare_bytes(a: Span[UInt8, _], b: Span[UInt8, _]) -> Int:
    """Unsigned byte order — the order object fields are listed in."""
    var n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return -1 if a[i] < b[i] else 1
    if len(a) == len(b):
        return 0
    return -1 if len(a) < len(b) else 1


# ── metadata ───────────────────────────────────────────────────────────────


struct VariantMetadata[origin: ImmOrigin](Copyable, Movable):
    """A parsed metadata buffer: the key dictionary objects refer into.

    Parsing checks the header, the version and that every offset lies inside
    the buffer and does not go backwards, so `key` never reads out of range.
    """

    var bytes: Span[UInt8, Self.origin]
    var version: Int
    var sorted: Bool
    """The writer promises the keys are unique and in byte order."""
    var offset_size: Int
    var dict_size: Int
    var _offsets_at: Int
    var _strings_at: Int

    def __init__(out self, bytes: Span[UInt8, Self.origin]) raises:
        self.bytes = bytes
        if len(bytes) == 0:
            raise Error("parquet.variant: metadata is empty")
        var h = Int(bytes[0])
        self.version = h & 0x0F
        if self.version != 1:
            raise Error(
                String(
                    "parquet.variant: metadata version ",
                    self.version,
                    " (only 1 is defined)",
                )
            )
        self.sorted = ((h >> 4) & 1) == 1
        self.offset_size = ((h >> 6) & 0x3) + 1
        self.dict_size = _le(
            bytes, 1, self.offset_size, "the metadata dictionary size"
        )
        self._offsets_at = 1 + self.offset_size
        # dict_size + 1 offsets must be present before any is read; this is
        # also what bounds a huge dict_size by the actual buffer.
        _need(
            bytes,
            self._offsets_at,
            (self.dict_size + 1) * self.offset_size,
            "the metadata offsets",
        )
        self._strings_at = (
            self._offsets_at + (self.dict_size + 1) * self.offset_size
        )
        var prev = 0
        for i in range(self.dict_size + 1):
            var o = _le(
                bytes,
                self._offsets_at + i * self.offset_size,
                self.offset_size,
                "a metadata offset",
            )
            if i == 0 and o != 0:
                raise Error("parquet.variant: first metadata offset is not 0")
            if o < prev:
                raise Error(
                    String(
                        "parquet.variant: metadata offset ",
                        i,
                        " goes backwards (",
                        o,
                        " after ",
                        prev,
                        ")",
                    )
                )
            prev = o
        _need(bytes, self._strings_at, prev, "the metadata strings")

    def __init__(out self, *, copy: Self):
        self.bytes = copy.bytes
        self.version = copy.version
        self.sorted = copy.sorted
        self.offset_size = copy.offset_size
        self.dict_size = copy.dict_size
        self._offsets_at = copy._offsets_at
        self._strings_at = copy._strings_at

    def __init__(out self, *, deinit move: Self):
        self.bytes = move.bytes
        self.version = move.version
        self.sorted = move.sorted
        self.offset_size = move.offset_size
        self.dict_size = move.dict_size
        self._offsets_at = move._offsets_at
        self._strings_at = move._strings_at

    def _offset(self, i: Int) raises -> Int:
        return _le(
            self.bytes,
            self._offsets_at + i * self.offset_size,
            self.offset_size,
            "a metadata offset",
        )

    def key_bytes(self, id: Int) raises -> Span[UInt8, Self.origin]:
        """The UTF-8 bytes of dictionary key `id`."""
        if id < 0 or id >= self.dict_size:
            raise Error(
                String(
                    "parquet.variant: field id ",
                    id,
                    " is past the metadata dictionary (",
                    self.dict_size,
                    " key(s))",
                )
            )
        var a = self._strings_at + self._offset(id)
        var z = self._strings_at + self._offset(id + 1)
        return self.bytes[a:z]

    def key(self, id: Int) raises -> String:
        """Dictionary key `id`, checked to be UTF-8."""
        return _utf8(self.key_bytes(id), "a metadata key")

    def find(self, name: Span[UInt8, _]) raises -> Int:
        """The id of key `name`, or -1. Binary search when the dictionary says
        it is sorted, a scan otherwise."""
        if self.sorted:
            var lo = 0
            var hi = self.dict_size - 1
            while lo <= hi:
                var mid = (lo + hi) // 2
                var c = _compare_bytes(self.key_bytes(mid), name)
                if c == 0:
                    return mid
                if c < 0:
                    lo = mid + 1
                else:
                    hi = mid - 1
            return -1
        for i in range(self.dict_size):
            if _compare_bytes(self.key_bytes(i), name) == 0:
                return i
        return -1


# ── values ─────────────────────────────────────────────────────────────────


struct Variant[mo: ImmOrigin, vo: ImmOrigin](Copyable, Movable):
    """One Variant value: a view of its metadata and of exactly its own bytes.

    Built from the two binaries of a row; `field`, `element` and `get` return
    views of the same buffers, so walking a value copies nothing.
    """

    var metadata: VariantMetadata[Self.mo]
    var value: Span[UInt8, Self.vo]
    """Exactly this value's bytes, header first."""

    def __init__(
        out self, metadata: Span[UInt8, Self.mo], value: Span[UInt8, Self.vo]
    ) raises:
        """Parse the metadata and the outermost value's header and length.

        Trailing bytes after the value are ignored. `validate()` checks the
        rest of the tree.
        """
        self.metadata = VariantMetadata(metadata)
        var n = _value_size(value)
        self.value = value[:n]

    def __init__(
        out self,
        var metadata: VariantMetadata[Self.mo],
        value: Span[UInt8, Self.vo],
    ) raises:
        self.metadata = metadata^
        var n = _value_size(value)
        self.value = value[:n]

    def __init__(out self, *, copy: Self):
        self.metadata = copy.metadata.copy()
        self.value = copy.value

    def __init__(out self, *, deinit move: Self):
        self.metadata = move.metadata^
        self.value = move.value

    # ── type inspection ───────────────────────────────────────────────────

    def basic_type(self) -> Int:
        return Int(self.value[0] & 0x3)

    def type_id(self) -> Int:
        """One of the `VT_*` constants. A short string is `VT_STRING`."""
        var basic = self.basic_type()
        if basic == VB_PRIMITIVE:
            return Int(self.value[0] >> 2)
        if basic == VB_SHORT_STRING:
            return VT_STRING
        if basic == VB_OBJECT:
            return VT_OBJECT
        return VT_ARRAY

    def type_name(self) -> String:
        return variant_type_name(self.type_id())

    def is_null(self) -> Bool:
        return self.type_id() == VT_NULL

    def is_object(self) -> Bool:
        return self.basic_type() == VB_OBJECT

    def is_array(self) -> Bool:
        return self.basic_type() == VB_ARRAY

    def _expect(self, ok: Bool, want: StringSpan) raises:
        if not ok:
            raise Error(
                String(
                    "parquet.variant: value is ",
                    self.type_name(),
                    ", not ",
                    want,
                )
            )

    # ── primitive accessors ───────────────────────────────────────────────

    def as_bool(self) raises -> Bool:
        var t = self.type_id()
        self._expect(t == VT_TRUE or t == VT_FALSE, "boolean")
        return t == VT_TRUE

    def as_int(self) raises -> Int64:
        """An int8, int16, int32 or int64, widened."""
        var t = self.type_id()
        if t == VT_INT8:
            return Int64(Int8(bitcast[DType.int8](self.value[1])))
        if t == VT_INT16:
            return Int64(
                bitcast[DType.int16](UInt16(_le(self.value, 1, 2, "an int16")))
            )
        if t == VT_INT32:
            return Int64(
                bitcast[DType.int32](UInt32(_le(self.value, 1, 4, "an int32")))
            )
        self._expect(t == VT_INT64, "an integer")
        return bitcast[DType.int64](_le_u64(self.value, 1, 8, "an int64"))

    def as_double(self) raises -> Float64:
        """A double, or a float widened to one."""
        var t = self.type_id()
        if t == VT_FLOAT:
            return Float64(
                bitcast[DType.float32](UInt32(_le(self.value, 1, 4, "a float")))
            )
        self._expect(t == VT_DOUBLE, "a double or a float")
        return bitcast[DType.float64](_le_u64(self.value, 1, 8, "a double"))

    def as_float(self) raises -> Float32:
        self._expect(self.type_id() == VT_FLOAT, "a float")
        return bitcast[DType.float32](UInt32(_le(self.value, 1, 4, "a float")))

    def string_bytes(self) raises -> Span[UInt8, Self.vo]:
        """The UTF-8 bytes of a string, short or long — not checked."""
        if self.basic_type() == VB_SHORT_STRING:
            var n = Int(self.value[0] >> 2)
            return self.value[1 : 1 + n]
        self._expect(self.type_id() == VT_STRING, "a string")
        var n = _le(self.value, 1, 4, "a string length")
        return self.value[5 : 5 + n]

    def as_string(self) raises -> String:
        return _utf8(self.string_bytes(), "a string value")

    def as_binary(self) raises -> Span[UInt8, Self.vo]:
        self._expect(self.type_id() == VT_BINARY, "binary")
        var n = _le(self.value, 1, 4, "a binary length")
        return self.value[5 : 5 + n]

    def decimal_scale(self) raises -> Int:
        var t = self.type_id()
        self._expect(
            t == VT_DECIMAL4 or t == VT_DECIMAL8 or t == VT_DECIMAL16,
            "a decimal",
        )
        var s = Int(self.value[1])
        if s > _MAX_DECIMAL_SCALE:
            raise Error(String("parquet.variant: decimal scale ", s, " > 38"))
        return s

    def decimal_unscaled(self) raises -> Int128:
        """The unscaled integer of a decimal4, decimal8 or decimal16."""
        var t = self.type_id()
        _ = self.decimal_scale()
        if t == VT_DECIMAL4:
            return Int128(
                bitcast[DType.int32](
                    UInt32(_le(self.value, 2, 4, "a decimal4"))
                )
            )
        if t == VT_DECIMAL8:
            return Int128(
                bitcast[DType.int64](_le_u64(self.value, 2, 8, "a decimal8"))
            )
        var lo = _le_u64(self.value, 2, 8, "a decimal16")
        var hi = _le_u64(self.value, 10, 8, "a decimal16")
        return bitcast[DType.int128]((UInt128(hi) << UInt128(64)) | UInt128(lo))

    def as_date(self) raises -> Int32:
        """Days since 1970-01-01."""
        self._expect(self.type_id() == VT_DATE, "a date")
        return bitcast[DType.int32](UInt32(_le(self.value, 1, 4, "a date")))

    def as_timestamp(self) raises -> Int64:
        """A timestamp or time: microseconds, or nanoseconds for the `_NANOS`
        types. `type_id()` says which, and whether it is UTC-adjusted."""
        var t = self.type_id()
        self._expect(
            t == VT_TIMESTAMP
            or t == VT_TIMESTAMP_NTZ
            or t == VT_TIMESTAMP_NANOS
            or t == VT_TIMESTAMP_NTZ_NANOS
            or t == VT_TIME_NTZ,
            "a timestamp or time",
        )
        return bitcast[DType.int64](_le_u64(self.value, 1, 8, "a timestamp"))

    def as_uuid(self) raises -> Span[UInt8, Self.vo]:
        """The 16 big-endian bytes of a UUID."""
        self._expect(self.type_id() == VT_UUID, "a uuid")
        return self.value[1:17]

    # ── objects and arrays ────────────────────────────────────────────────

    def num_elements(self) raises -> Int:
        """Fields of an object, elements of an array."""
        return _container(self.value).count

    def _child(self, c: _Container, i: Int) raises -> Self:
        var off = _le(
            self.value,
            c.offsets_at + i * c.offset_size,
            c.offset_size,
            "an element offset",
        )
        var start = c.data_at + off
        if start >= c.size:
            raise Error(
                String(
                    "parquet.variant: element ",
                    i,
                    " starts at offset ",
                    off,
                    ", past the ",
                    c.size - c.data_at,
                    " byte(s) of data",
                )
            )
        return Self(self.metadata.copy(), self.value[start : c.size])

    def field_id(self, i: Int) raises -> Int:
        """The dictionary id of field `i` of an object."""
        self._expect(self.is_object(), "an object")
        var c = _container(self.value)
        if i < 0 or i >= c.count:
            raise Error(String("parquet.variant: no field ", i))
        return _le(
            self.value, c.ids_at + i * c.id_size, c.id_size, "a field id"
        )

    def field_name(self, i: Int) raises -> String:
        return self.metadata.key(self.field_id(i))

    def field_at(self, i: Int) raises -> Self:
        """The value of field `i` of an object, in field order."""
        self._expect(self.is_object(), "an object")
        var c = _container(self.value)
        if i < 0 or i >= c.count:
            raise Error(String("parquet.variant: no field ", i))
        return self._child(c, i)

    def field(self, name: StringSpan) raises -> Optional[Self]:
        """The value of field `name`, or None when the object has no such
        field. Raises if this is not an object."""
        self._expect(self.is_object(), "an object")
        var c = _container(self.value)
        var want = name.as_bytes()
        for i in range(c.count):
            var id = _le(
                self.value, c.ids_at + i * c.id_size, c.id_size, "a field id"
            )
            if _compare_bytes(self.metadata.key_bytes(id), want) == 0:
                return self._child(c, i)
        return None

    def element(self, i: Int) raises -> Self:
        """Element `i` of an array."""
        self._expect(self.is_array(), "an array")
        var c = _container(self.value)
        if i < 0 or i >= c.count:
            raise Error(
                String(
                    "parquet.variant: index ",
                    i,
                    " out of ",
                    c.count,
                    " element(s)",
                )
            )
        return self._child(c, i)

    def get(self, path: StringSpan) raises -> Optional[Self]:
        """Follow `path` — `a.b[2].c`, field names and array indices — and
        return the value there, or None when a field is absent, an index is
        out of range or a step meets a value of the wrong kind.

        A field name containing `.` or `[` cannot be addressed this way; use
        `field` for it. An empty path is this value.
        """
        var cur = self.copy()
        var b = path.as_bytes()
        var i = 0
        var n = len(b)
        while i < n:
            if b[i] == UInt8(ord(".")):
                i += 1
                continue
            if b[i] == UInt8(ord("[")):
                var j = i + 1
                var idx = 0
                var digits = 0
                while (
                    j < n
                    and b[j] >= UInt8(ord("0"))
                    and b[j] <= UInt8(ord("9"))
                ):
                    if digits < 18:
                        idx = idx * 10 + Int(b[j] - UInt8(ord("0")))
                    digits += 1
                    j += 1
                if (
                    digits == 0
                    or digits > 18
                    or j >= n
                    or b[j] != UInt8(ord("]"))
                ):
                    raise Error(
                        String(
                            "parquet.variant: bad array index in path '",
                            path,
                            "'",
                        )
                    )
                i = j + 1
                if not cur.is_array():
                    return None
                if idx >= cur.num_elements():
                    return None
                cur = cur.element(idx)
                continue
            var j = i
            while j < n and b[j] != UInt8(ord(".")) and b[j] != UInt8(ord("[")):
                j += 1
            if not cur.is_object():
                return None
            var got = cur.field(StringSpan(unsafe_from_utf8=b[i:j]))
            if not got:
                return None
            cur = got.take()
            i = j
        return cur^

    # ── validation and rendering ──────────────────────────────────────────

    def validate(self) raises:
        """Check the whole tree: every offset, length, field id, type id and
        string, field names in order and unique, nesting within
        `MAX_VARIANT_DEPTH`."""
        _validate(self, 0)

    def to_json(self) raises -> String:
        """The value as compact JSON.

        Objects keep their field order (which the encoding requires to be by
        name), numbers are written exactly (decimals with their scale, doubles
        and floats round-trippable, NaN and infinities as the strings `"NaN"`,
        `"Infinity"`, `"-Infinity"`), dates, times and timestamps as ISO-8601
        strings (`2025-04-16`, `12:33:54.123456`, `2025-04-16T12:34:56.780000`
        with `+00:00` when UTC-adjusted), binary as base64 and UUIDs in their
        8-4-4-4-12 form.
        """
        var out = String()
        _render(self, out, 0)
        return out^


def _validate(v: Variant, depth: Int) raises:
    if depth > MAX_VARIANT_DEPTH:
        raise Error(
            String(
                "parquet.variant: nested deeper than ",
                MAX_VARIANT_DEPTH,
                " levels",
            )
        )
    var t = v.type_id()
    if t == VT_STRING:
        _ = v.as_string()
        return
    if t == VT_DECIMAL4 or t == VT_DECIMAL8 or t == VT_DECIMAL16:
        _ = v.decimal_scale()
        return
    if t != VT_OBJECT and t != VT_ARRAY:
        return
    var c = _container(v.value)
    var prev_name = List[UInt8]()
    for i in range(c.count):
        var child = v._child(c, i)
        var off = _le(
            v.value,
            c.offsets_at + i * c.offset_size,
            c.offset_size,
            "an element offset",
        )
        if c.data_at + off + len(child.value) > c.size:
            raise Error(
                String(
                    "parquet.variant: element ",
                    i,
                    " runs past the end of its object or array",
                )
            )
        if t == VT_OBJECT:
            var id = _le(
                v.value, c.ids_at + i * c.id_size, c.id_size, "a field id"
            )
            var name = v.metadata.key_bytes(id)
            _ = _utf8(name, "a field name")
            if i > 0 and _compare_bytes(Span(prev_name), name) >= 0:
                raise Error(
                    String(
                        "parquet.variant: object field '",
                        _utf8(name, "a field name"),
                        "' is out of order or repeated",
                    )
                )
            prev_name.clear()
            prev_name.extend(name)
        _validate(child, depth + 1)


# ── JSON rendering ─────────────────────────────────────────────────────────

comptime _HEX = "0123456789abcdef"
comptime _B64 = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
)


def json_quote(mut out: String, s: Span[UInt8, _]):
    """Append `s` (UTF-8) as a JSON string literal."""
    var hex = StringSpan(_HEX).as_bytes()
    var buf = List[UInt8](capacity=len(s) + 2)
    buf.append(UInt8(ord('"')))
    for i in range(len(s)):
        var c = s[i]
        if c == UInt8(ord('"')) or c == UInt8(ord("\\")):
            buf.append(UInt8(ord("\\")))
            buf.append(c)
        elif c == 0x0A:
            buf.append(UInt8(ord("\\")))
            buf.append(UInt8(ord("n")))
        elif c == 0x0D:
            buf.append(UInt8(ord("\\")))
            buf.append(UInt8(ord("r")))
        elif c == 0x09:
            buf.append(UInt8(ord("\\")))
            buf.append(UInt8(ord("t")))
        elif c < 0x20:
            buf.append(UInt8(ord("\\")))
            buf.append(UInt8(ord("u")))
            buf.append(UInt8(ord("0")))
            buf.append(UInt8(ord("0")))
            buf.append(hex[Int(c >> 4)])
            buf.append(hex[Int(c & 0xF)])
        else:
            buf.append(c)
    buf.append(UInt8(ord('"')))
    out += StringSpan(unsafe_from_utf8=Span(buf))


def _base64(b: Span[UInt8, _]) -> String:
    var tab = StringSpan(_B64).as_bytes()
    var out = List[UInt8](capacity=(len(b) + 2) // 3 * 4)
    var i = 0
    while i + 2 < len(b):
        var n = (Int(b[i]) << 16) | (Int(b[i + 1]) << 8) | Int(b[i + 2])
        out.append(tab[(n >> 18) & 63])
        out.append(tab[(n >> 12) & 63])
        out.append(tab[(n >> 6) & 63])
        out.append(tab[n & 63])
        i += 3
    var rest = len(b) - i
    if rest == 1:
        var n = Int(b[i]) << 16
        out.append(tab[(n >> 18) & 63])
        out.append(tab[(n >> 12) & 63])
        out.append(UInt8(ord("=")))
        out.append(UInt8(ord("=")))
    elif rest == 2:
        var n = (Int(b[i]) << 16) | (Int(b[i + 1]) << 8)
        out.append(tab[(n >> 18) & 63])
        out.append(tab[(n >> 12) & 63])
        out.append(tab[(n >> 6) & 63])
        out.append(UInt8(ord("=")))
    return String(StringSpan(unsafe_from_utf8=Span(out)))


def _pad(v: Int, width: Int) -> String:
    var s = String(v)
    var out = String()
    for _ in range(width - s.byte_length()):
        out += "0"
    out += s
    return out^


def civil_from_days(days: Int) -> Tuple[Int, Int, Int]:
    """Year, month and day of `days` since 1970-01-01, proleptic Gregorian
    (Howard Hinnant's `civil_from_days`)."""
    var z = days + 719468
    var era = (z if z >= 0 else z - 146096) // 146097
    var doe = z - era * 146097
    var yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    var y = yoe + era * 400
    var doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    var mp = (5 * doy + 2) // 153
    var d = doy - (153 * mp + 2) // 5 + 1
    var m = mp + 3 if mp < 10 else mp - 9
    if m <= 2:
        y += 1
    return (y, m, d)


def _date_string(days: Int) -> String:
    var ymd = civil_from_days(days)
    var y = ymd[0]
    var out = String()
    if y < 0:
        out += "-"
        y = -y
    out += _pad(y, 4)
    out += String("-", _pad(ymd[1], 2), "-", _pad(ymd[2], 2))
    return out^


def _time_string(of_day: Int, frac: Int, digits: Int) -> String:
    """`HH:MM:SS.fff…` from seconds into the day and a fraction of `digits`."""
    return String(
        _pad(of_day // 3600, 2),
        ":",
        _pad((of_day // 60) % 60, 2),
        ":",
        _pad(of_day % 60, 2),
        ".",
        _pad(frac, digits),
    )


def _timestamp_string(
    v: Int64, per_second: Int, digits: Int, utc: Bool
) -> String:
    var t = Int(v)
    var secs = t // per_second
    var frac = t - secs * per_second
    var days = secs // 86400
    var of_day = secs - days * 86400
    var out = String(
        _date_string(days), "T", _time_string(of_day, frac, digits)
    )
    if utc:
        out += "+00:00"
    return out^


def _decimal_string(unscaled: Int128, scale: Int) -> String:
    var neg = unscaled < 0
    var mag = String(-unscaled if neg else unscaled)
    var out = String("-") if neg else String()
    if scale == 0:
        out += mag
        return out^
    var n = mag.byte_length()
    if n <= scale:
        out += "0."
        for _ in range(scale - n):
            out += "0"
        out += mag
        return out^
    var b = mag.as_bytes()
    out += StringSpan(unsafe_from_utf8=b[: n - scale])
    out += "."
    out += StringSpan(unsafe_from_utf8=b[n - scale :])
    return out^


def _float_json(v: Float64) -> String:
    if isnan(v):
        return '"NaN"'
    if isinf(v):
        return '"Infinity"' if v > 0 else '"-Infinity"'
    return String(v)


def _uuid_string(b: Span[UInt8, _]) -> String:
    var hex = StringSpan(_HEX).as_bytes()
    var out = List[UInt8](capacity=36)
    for i in range(16):
        if i == 4 or i == 6 or i == 8 or i == 10:
            out.append(UInt8(ord("-")))
        out.append(hex[Int(b[i] >> 4)])
        out.append(hex[Int(b[i] & 0xF)])
    return String(StringSpan(unsafe_from_utf8=Span(out)))


def _render(v: Variant, mut out: String, depth: Int) raises:
    if depth > MAX_VARIANT_DEPTH:
        raise Error(
            String(
                "parquet.variant: nested deeper than ",
                MAX_VARIANT_DEPTH,
                " levels",
            )
        )
    var t = v.type_id()
    if t == VT_NULL:
        out += "null"
    elif t == VT_TRUE:
        out += "true"
    elif t == VT_FALSE:
        out += "false"
    elif t == VT_INT8 or t == VT_INT16 or t == VT_INT32 or t == VT_INT64:
        out += String(v.as_int())
    elif t == VT_DOUBLE:
        out += _float_json(v.as_double())
    elif t == VT_FLOAT:
        var f = v.as_float()
        if isnan(f) or isinf(f):
            out += _float_json(Float64(f))
        else:
            out += String(f)
    elif t == VT_DECIMAL4 or t == VT_DECIMAL8 or t == VT_DECIMAL16:
        out += _decimal_string(v.decimal_unscaled(), v.decimal_scale())
    elif t == VT_DATE:
        out += String('"', _date_string(Int(v.as_date())), '"')
    elif t == VT_TIMESTAMP or t == VT_TIMESTAMP_NTZ:
        out += String(
            '"',
            _timestamp_string(
                v.as_timestamp(), 1_000_000, 6, t == VT_TIMESTAMP
            ),
            '"',
        )
    elif t == VT_TIMESTAMP_NANOS or t == VT_TIMESTAMP_NTZ_NANOS:
        out += String(
            '"',
            _timestamp_string(
                v.as_timestamp(), 1_000_000_000, 9, t == VT_TIMESTAMP_NANOS
            ),
            '"',
        )
    elif t == VT_TIME_NTZ:
        var us = Int(v.as_timestamp())
        if us < 0 or us >= 86400 * 1_000_000:
            raise Error(
                String("parquet.variant: time ", us, " µs is not in a day")
            )
        out += String(
            '"', _time_string(us // 1_000_000, us % 1_000_000, 6), '"'
        )
    elif t == VT_BINARY:
        out += String('"', _base64(v.as_binary()), '"')
    elif t == VT_STRING:
        var s = v.string_bytes()
        _ = _utf8(s, "a string value")
        json_quote(out, s)
    elif t == VT_UUID:
        out += String('"', _uuid_string(v.as_uuid()), '"')
    elif t == VT_OBJECT:
        var c = _container(v.value)
        out += "{"
        for i in range(c.count):
            if i:
                out += ","
            var id = _le(
                v.value, c.ids_at + i * c.id_size, c.id_size, "a field id"
            )
            var name = v.metadata.key_bytes(id)
            _ = _utf8(name, "a field name")
            json_quote(out, name)
            out += ":"
            _render(v._child(c, i), out, depth + 1)
        out += "}"
    elif t == VT_ARRAY:
        var c = _container(v.value)
        out += "["
        for i in range(c.count):
            if i:
                out += ","
            _render(v._child(c, i), out, depth + 1)
        out += "]"
    else:
        raise Error(
            String(
                "parquet.variant: unknown primitive type id ", t, " in a value"
            )
        )


# ── encoding ───────────────────────────────────────────────────────────────


def _put_le(mut out: List[UInt8], v: UInt64, n: Int):
    for k in range(n):
        out.append(UInt8((v >> UInt64(8 * k)) & 0xFF))


def _width_for(v: Int) -> Int:
    """Bytes (1 to 4) an unsigned `v` needs."""
    if v < 0x100:
        return 1
    if v < 0x10000:
        return 2
    if v < 0x1000000:
        return 3
    return 4


def _primitive_header(id: Int) -> UInt8:
    return UInt8((id << 2) | VB_PRIMITIVE)


def encode_null(mut out: List[UInt8]):
    out.append(_primitive_header(VT_NULL))


def encode_bool(mut out: List[UInt8], v: Bool):
    out.append(_primitive_header(VT_TRUE if v else VT_FALSE))


def encode_int(mut out: List[UInt8], v: Int64):
    """An integer in the smallest of int8, int16, int32, int64 that holds it."""
    var u = bitcast[DType.uint64](v)
    if v >= -128 and v <= 127:
        out.append(_primitive_header(VT_INT8))
        _put_le(out, u, 1)
    elif v >= -32768 and v <= 32767:
        out.append(_primitive_header(VT_INT16))
        _put_le(out, u, 2)
    elif v >= -2147483648 and v <= 2147483647:
        out.append(_primitive_header(VT_INT32))
        _put_le(out, u, 4)
    else:
        out.append(_primitive_header(VT_INT64))
        _put_le(out, u, 8)


def encode_int_as(mut out: List[UInt8], v: Int64, type_id: Int) raises:
    """An integer in exactly the width `type_id` (`VT_INT8`…`VT_INT64`) names;
    raises if it does not fit."""
    var width: Int
    var lo: Int64
    var hi: Int64
    if type_id == VT_INT8:
        width = 1
        lo = -128
        hi = 127
    elif type_id == VT_INT16:
        width = 2
        lo = -32768
        hi = 32767
    elif type_id == VT_INT32:
        width = 4
        lo = -2147483648
        hi = 2147483647
    elif type_id == VT_INT64:
        width = 8
        lo = Int64.min
        hi = Int64.max
    else:
        raise Error(
            String("parquet.variant: ", type_id, " is not an integer type")
        )
    if v < lo or v > hi:
        raise Error(
            String(
                "parquet.variant: ",
                v,
                " does not fit ",
                variant_type_name(type_id),
            )
        )
    out.append(_primitive_header(type_id))
    _put_le(out, bitcast[DType.uint64](v), width)


def encode_double(mut out: List[UInt8], v: Float64):
    out.append(_primitive_header(VT_DOUBLE))
    _put_le(out, bitcast[DType.uint64](v), 8)


def encode_float(mut out: List[UInt8], v: Float32):
    out.append(_primitive_header(VT_FLOAT))
    _put_le(out, UInt64(bitcast[DType.uint32](v)), 4)


def encode_string(mut out: List[UInt8], s: Span[UInt8, _]) raises:
    """A string; under 64 bytes as a short string. Must be UTF-8."""
    _ = _utf8(s, "a string to encode")
    if len(s) < 64:
        out.append(UInt8((len(s) << 2) | VB_SHORT_STRING))
    else:
        if len(s) > 0xFFFFFFFF:
            raise Error("parquet.variant: string longer than 4 GiB")
        out.append(_primitive_header(VT_STRING))
        _put_le(out, UInt64(len(s)), 4)
    out.extend(s)


def encode_binary(mut out: List[UInt8], b: Span[UInt8, _]) raises:
    if len(b) > 0xFFFFFFFF:
        raise Error("parquet.variant: binary longer than 4 GiB")
    out.append(_primitive_header(VT_BINARY))
    _put_le(out, UInt64(len(b)), 4)
    out.extend(b)


def encode_decimal(
    mut out: List[UInt8], unscaled: Int128, scale: Int, precision: Int = 0
) raises:
    """A decimal: decimal4 up to precision 9, decimal8 up to 18, decimal16 up
    to 38. With `precision` 0 the width is the smallest that holds
    `unscaled`."""
    if scale < 0 or scale > _MAX_DECIMAL_SCALE:
        raise Error(String("parquet.variant: decimal scale ", scale))
    var mag = -unscaled if unscaled < 0 else unscaled
    var p = precision
    if p == 0:
        p = 1
        var lim = Int128(10)
        while lim <= mag and p < 39:
            lim *= 10
            p += 1
    if p > 38:
        raise Error("parquet.variant: decimal precision over 38")
    var u = bitcast[DType.uint128](unscaled)
    if p <= 9:
        out.append(_primitive_header(VT_DECIMAL4))
        out.append(UInt8(scale))
        _put_le(out, UInt64(u & UInt128(0xFFFFFFFFFFFFFFFF)), 4)
    elif p <= 18:
        out.append(_primitive_header(VT_DECIMAL8))
        out.append(UInt8(scale))
        _put_le(out, UInt64(u & UInt128(0xFFFFFFFFFFFFFFFF)), 8)
    else:
        out.append(_primitive_header(VT_DECIMAL16))
        out.append(UInt8(scale))
        _put_le(out, UInt64(u & UInt128(0xFFFFFFFFFFFFFFFF)), 8)
        _put_le(out, UInt64(u >> UInt128(64)), 8)


def encode_date(mut out: List[UInt8], days: Int32):
    out.append(_primitive_header(VT_DATE))
    _put_le(out, UInt64(bitcast[DType.uint32](days)), 4)


def encode_timestamp(
    mut out: List[UInt8], v: Int64, utc: Bool, nanos: Bool = False
):
    """Microseconds (or nanoseconds) since the epoch."""
    var id: Int
    if nanos:
        id = VT_TIMESTAMP_NANOS if utc else VT_TIMESTAMP_NTZ_NANOS
    else:
        id = VT_TIMESTAMP if utc else VT_TIMESTAMP_NTZ
    out.append(_primitive_header(id))
    _put_le(out, bitcast[DType.uint64](v), 8)


def encode_time(mut out: List[UInt8], micros: Int64):
    """Microseconds since midnight, no time zone."""
    out.append(_primitive_header(VT_TIME_NTZ))
    _put_le(out, bitcast[DType.uint64](micros), 8)


def encode_uuid(mut out: List[UInt8], b: Span[UInt8, _]) raises:
    """16 big-endian bytes."""
    if len(b) != 16:
        raise Error(String("parquet.variant: a UUID is 16 bytes, not ", len(b)))
    out.append(_primitive_header(VT_UUID))
    out.extend(b)


def _put_container(
    mut out: List[UInt8],
    basic: Int,
    ids: List[Int],
    values: List[List[UInt8]],
) raises:
    var n = len(values)
    var total = 0
    for i in range(n):
        total += len(values[i])
    if total > 0xFFFFFFFF:
        raise Error("parquet.variant: object or array larger than 4 GiB")
    var off_size = _width_for(total)
    var large = n > 255
    var header: Int
    if basic == VB_OBJECT:
        var max_id = 0
        for i in range(n):
            if ids[i] > max_id:
                max_id = ids[i]
        var id_size = _width_for(max_id)
        header = (Int(large) << 4) | ((id_size - 1) << 2) | (off_size - 1)
        out.append(UInt8((header << 2) | VB_OBJECT))
        _put_le(out, UInt64(n), 4 if large else 1)
        for i in range(n):
            _put_le(out, UInt64(ids[i]), id_size)
    else:
        header = (Int(large) << 2) | (off_size - 1)
        out.append(UInt8((header << 2) | VB_ARRAY))
        _put_le(out, UInt64(n), 4 if large else 1)
    var at = 0
    for i in range(n):
        _put_le(out, UInt64(at), off_size)
        at += len(values[i])
    _put_le(out, UInt64(at), off_size)
    for i in range(n):
        out.extend(Span(values[i]))


def encode_array(mut out: List[UInt8], values: List[List[UInt8]]) raises:
    """An array of already-encoded element values."""
    _put_container(out, VB_ARRAY, List[Int](), values)


def _merge_sort(mut idx: List[Int], keys: List[List[UInt8]]):
    """Sort `idx` by `keys[idx[i]]` in unsigned byte order, stably."""
    var n = len(idx)
    var tmp = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var a = lo
            var b = mid
            var k = lo
            while a < mid and b < hi:
                if _compare_bytes(Span(keys[idx[b]]), Span(keys[idx[a]])) < 0:
                    tmp[k] = idx[b]
                    b += 1
                else:
                    tmp[k] = idx[a]
                    a += 1
                k += 1
            while a < mid:
                tmp[k] = idx[a]
                a += 1
                k += 1
            while b < hi:
                tmp[k] = idx[b]
                b += 1
                k += 1
            lo = hi
        for i in range(n):
            idx[i] = tmp[i]
        width *= 2


def encode_object(
    mut out: List[UInt8],
    names: List[List[UInt8]],
    ids: List[Int],
    values: List[List[UInt8]],
) raises:
    """An object from already-encoded field values, given each field's name
    and its id in the metadata the value will travel with. Fields may come in
    any order; they are written sorted by name, as the encoding requires. A
    name that appears twice raises."""
    var n = len(values)
    if len(names) != n or len(ids) != n:
        raise Error("parquet.variant: names, ids and values differ in length")
    var order = List[Int](capacity=n)
    for i in range(n):
        order.append(i)
    _merge_sort(order, names)
    var sorted_ids = List[Int](capacity=n)
    var sorted_values = List[List[UInt8]](capacity=n)
    for k in range(n):
        var i = order[k]
        if (
            k > 0
            and _compare_bytes(Span(names[i]), Span(names[order[k - 1]])) == 0
        ):
            raise Error(
                String(
                    "parquet.variant: object field '",
                    _utf8(Span(names[i]), "a field name"),
                    "' appears twice",
                )
            )
        sorted_ids.append(ids[i])
        sorted_values.append(values[i].copy())
    _put_container(out, VB_OBJECT, sorted_ids, sorted_values)


struct VariantBuilder(Defaultable, Movable):
    """The metadata dictionary of values being built.

    `key_id` hands out an id per distinct field name; `metadata()` writes the
    dictionary those ids index, marked sorted when the names happen to be in
    byte order. One builder per row is the usual shape — each row's
    `metadata` then holds only that row's keys — but nothing stops a builder
    being shared by values that will travel with the same metadata.
    """

    var names: List[List[UInt8]]
    var _ids: Dict[String, Int]

    def __init__(out self):
        self.names = List[List[UInt8]]()
        self._ids = Dict[String, Int]()

    def __init__(out self, *, deinit move: Self):
        self.names = move.names^
        self._ids = move._ids^

    def reset(mut self):
        self.names.clear()
        self._ids = Dict[String, Int]()

    def key_id(mut self, name: StringSpan) -> Int:
        var key = String(name)
        var got = self._ids.get(key)
        if got:
            return got.value()
        var id = len(self.names)
        var b = List[UInt8]()
        b.extend(name.as_bytes())
        self.names.append(b^)
        self._ids[key^] = id
        return id

    def object(
        mut self,
        mut out: List[UInt8],
        names: List[String],
        values: List[List[UInt8]],
    ) raises:
        """`encode_object`, taking the ids from this builder."""
        var keys = List[List[UInt8]](capacity=len(names))
        var ids = List[Int](capacity=len(names))
        for i in range(len(names)):
            var b = List[UInt8]()
            b.extend(names[i].as_bytes())
            keys.append(b^)
            ids.append(self.key_id(names[i]))
        encode_object(out, keys, ids, values)

    def metadata(self) raises -> List[UInt8]:
        var total = 0
        # An empty dictionary is written unsorted, as Spark and Iceberg write
        # it: `01 00 00`.
        var sorted = len(self.names) > 0
        for i in range(len(self.names)):
            total += len(self.names[i])
            if (
                i > 0
                and _compare_bytes(Span(self.names[i - 1]), Span(self.names[i]))
                >= 0
            ):
                sorted = False
        if total > 0xFFFFFFFF or len(self.names) > 0xFFFFFFFF:
            raise Error("parquet.variant: metadata larger than 4 GiB")
        var size = _width_for(max(total, len(self.names)))
        var out = List[UInt8]()
        out.append(UInt8(1 | (Int(sorted) << 4) | ((size - 1) << 6)))
        _put_le(out, UInt64(len(self.names)), size)
        var at = 0
        for i in range(len(self.names)):
            _put_le(out, UInt64(at), size)
            at += len(self.names[i])
        _put_le(out, UInt64(at), size)
        for i in range(len(self.names)):
            out.extend(Span(self.names[i]))
        return out^

    def from_json(mut self, text: StringSpan) raises -> List[UInt8]:
        """Encode JSON `text` as a value whose keys go into this builder.

        Integers take the smallest integer type that holds them, other numbers
        (and integers past int64) are doubles; `true`, `false`, `null`,
        strings, arrays and objects map to themselves. A key repeated within
        one object raises, as does anything that is not exactly one JSON
        value.
        """
        var p = _JsonParser(text.as_bytes())
        var out = List[UInt8]()
        p.value(self, out, 0)
        p.skip_ws()
        if p.pos != len(p.text):
            raise p.fail("trailing characters after the JSON value")
        return out^


def variant_from_json(
    text: StringSpan,
) raises -> Tuple[List[UInt8], List[UInt8]]:
    """`(metadata, value)` for JSON `text` — see `VariantBuilder.from_json`."""
    var b = VariantBuilder()
    var value = b.from_json(text)
    return (b.metadata(), value^)


struct _JsonParser[o: ImmOrigin]:
    var text: Span[UInt8, Self.o]
    var pos: Int

    def __init__(out self, text: Span[UInt8, Self.o]):
        self.text = text
        self.pos = 0

    def fail(self, what: StringSpan) -> Error:
        return Error(
            String("parquet.variant: JSON at byte ", self.pos, ": ", what)
        )

    def skip_ws(mut self):
        while self.pos < len(self.text):
            var c = self.text[self.pos]
            if c == 0x20 or c == 0x09 or c == 0x0A or c == 0x0D:
                self.pos += 1
            else:
                break

    def _peek(self) raises -> UInt8:
        if self.pos >= len(self.text):
            raise self.fail("unexpected end of input")
        return self.text[self.pos]

    def _literal(mut self, word: StringSpan) raises:
        var w = word.as_bytes()
        if self.pos + len(w) > len(self.text):
            raise self.fail("unexpected end of input")
        for i in range(len(w)):
            if self.text[self.pos + i] != w[i]:
                raise self.fail("unknown literal")
        self.pos += len(w)

    def value(
        mut self, mut b: VariantBuilder, mut out: List[UInt8], depth: Int
    ) raises:
        if depth > MAX_VARIANT_DEPTH:
            raise self.fail("nested too deeply")
        self.skip_ws()
        var c = self._peek()
        if c == UInt8(ord("{")):
            self.pos += 1
            var names = List[String]()
            var values = List[List[UInt8]]()
            self.skip_ws()
            if self._peek() == UInt8(ord("}")):
                self.pos += 1
            else:
                while True:
                    self.skip_ws()
                    if self._peek() != UInt8(ord('"')):
                        raise self.fail("expected a string key")
                    names.append(
                        String(StringSpan(unsafe_from_utf8=Span(self.string())))
                    )
                    self.skip_ws()
                    if self._peek() != UInt8(ord(":")):
                        raise self.fail("expected ':'")
                    self.pos += 1
                    var v = List[UInt8]()
                    self.value(b, v, depth + 1)
                    values.append(v^)
                    self.skip_ws()
                    var d = self._peek()
                    self.pos += 1
                    if d == UInt8(ord("}")):
                        break
                    if d != UInt8(ord(",")):
                        raise self.fail("expected ',' or '}'")
            b.object(out, names, values)
        elif c == UInt8(ord("[")):
            self.pos += 1
            var values = List[List[UInt8]]()
            self.skip_ws()
            if self._peek() == UInt8(ord("]")):
                self.pos += 1
            else:
                while True:
                    var v = List[UInt8]()
                    self.value(b, v, depth + 1)
                    values.append(v^)
                    self.skip_ws()
                    var d = self._peek()
                    self.pos += 1
                    if d == UInt8(ord("]")):
                        break
                    if d != UInt8(ord(",")):
                        raise self.fail("expected ',' or ']'")
            encode_array(out, values)
        elif c == UInt8(ord('"')):
            var s = self.string()
            encode_string(out, Span(s))
        elif c == UInt8(ord("t")):
            self._literal("true")
            encode_bool(out, True)
        elif c == UInt8(ord("f")):
            self._literal("false")
            encode_bool(out, False)
        elif c == UInt8(ord("n")):
            self._literal("null")
            encode_null(out)
        else:
            self.number(out)

    def _hex4(mut self) raises -> Int:
        if self.pos + 4 > len(self.text):
            raise self.fail("short \\u escape")
        var v = 0
        for _ in range(4):
            var c = Int(self.text[self.pos])
            var d: Int
            if c >= ord("0") and c <= ord("9"):
                d = c - ord("0")
            elif c >= ord("a") and c <= ord("f"):
                d = c - ord("a") + 10
            elif c >= ord("A") and c <= ord("F"):
                d = c - ord("A") + 10
            else:
                raise self.fail("bad \\u escape")
            v = v * 16 + d
            self.pos += 1
        return v

    def string(mut self) raises -> List[UInt8]:
        """The decoded UTF-8 bytes of the string literal at `pos`."""
        self.pos += 1  # the opening quote
        var out = List[UInt8]()
        while True:
            if self.pos >= len(self.text):
                raise self.fail("unterminated string")
            var c = self.text[self.pos]
            self.pos += 1
            if c == UInt8(ord('"')):
                break
            if c < 0x20:
                raise self.fail("control character in a string")
            if c != UInt8(ord("\\")):
                out.append(c)
                continue
            var e = self._peek()
            self.pos += 1
            if e == UInt8(ord("n")):
                out.append(0x0A)
            elif e == UInt8(ord("t")):
                out.append(0x09)
            elif e == UInt8(ord("r")):
                out.append(0x0D)
            elif e == UInt8(ord("b")):
                out.append(0x08)
            elif e == UInt8(ord("f")):
                out.append(0x0C)
            elif e == UInt8(ord("u")):
                var cp = self._hex4()
                if cp >= 0xD800 and cp <= 0xDBFF:
                    if (
                        self.pos + 1 < len(self.text)
                        and self.text[self.pos] == UInt8(ord("\\"))
                        and self.text[self.pos + 1] == UInt8(ord("u"))
                    ):
                        self.pos += 2
                        var lo = self._hex4()
                        if lo < 0xDC00 or lo > 0xDFFF:
                            raise self.fail("unpaired surrogate")
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                    else:
                        raise self.fail("unpaired surrogate")
                elif cp >= 0xDC00 and cp <= 0xDFFF:
                    raise self.fail("unpaired surrogate")
                _put_utf8(out, cp)
            elif (
                e == UInt8(ord('"'))
                or e == UInt8(ord("\\"))
                or e == UInt8(ord("/"))
            ):
                out.append(e)
            else:
                raise self.fail("bad escape")
        _ = _utf8(Span(out), "a JSON string")
        return out^

    def number(mut self, mut out: List[UInt8]) raises:
        var start = self.pos
        var is_int = True
        if self.pos < len(self.text) and self.text[self.pos] == UInt8(ord("-")):
            self.pos += 1
        var digits = 0
        while self.pos < len(self.text):
            var c = self.text[self.pos]
            if c >= UInt8(ord("0")) and c <= UInt8(ord("9")):
                digits += 1
            elif (
                c == UInt8(ord("."))
                or c == UInt8(ord("e"))
                or c == UInt8(ord("E"))
                or c == UInt8(ord("+"))
                or c == UInt8(ord("-"))
            ):
                is_int = False
            else:
                break
            self.pos += 1
        if digits == 0:
            raise self.fail("expected a value")
        var lit = StringSpan(unsafe_from_utf8=self.text[start : self.pos])
        if is_int and digits <= 18:
            encode_int(out, Int64(atol(lit)))
            return
        if is_int:
            # Past 18 digits it may still fit an int64; atol says if not.
            try:
                encode_int(out, Int64(atol(lit)))
                return
            except:
                pass
        try:
            encode_double(out, atof(lit))
        except:
            raise self.fail("malformed number")


def _put_utf8(mut out: List[UInt8], cp: Int):
    if cp < 0x80:
        out.append(UInt8(cp))
    elif cp < 0x800:
        out.append(UInt8(0xC0 | (cp >> 6)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    elif cp < 0x10000:
        out.append(UInt8(0xE0 | (cp >> 12)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    else:
        out.append(UInt8(0xF0 | (cp >> 18)))
        out.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))


def validate_variant(metadata: Span[UInt8, _], value: Span[UInt8, _]) raises:
    """Raise unless `(metadata, value)` is a well-formed Variant and `value`
    holds exactly one value."""
    var v = Variant(metadata, value)
    if len(v.value) != len(value):
        raise Error(
            String(
                "parquet.variant: ",
                len(value) - len(v.value),
                " trailing byte(s) after the value",
            )
        )
    v.validate()
