"""Split-block bloom filters — `might_contain` for equality predicates, and
the filters `ParquetWriter` writes.

Parquet's bloom filter is the "split block" design: the bit set is a sequence
of 32-byte blocks of eight 32-bit words, a value picks one block from the top
32 bits of its XXH64 hash, and eight salts turn the bottom 32 bits into one bit
per word. A value is definitely absent if any of those eight bits is clear.

```mojo
var bf = read_bloom_filter(Span(file_bytes), cm)
if bf and not bf.value().might_contain_string("alice"):
    ...  # this row group cannot contain it
```

`ParquetReader.bloom_filter(rg, leaf)` is the same read by row group and leaf.
To write filters, put a `BloomFilterOptions` per column in
`WriterOptions.bloom_filters`.
"""

from hashes import xxh64
from parquet.encoding import PK_BOOL, PK_FIXED, PhysBuffer
from parquet.stats import (
    SV_BOOL,
    SV_BYTES,
    SV_FLOAT,
    SV_INT,
    SV_UINT,
    ScalarValue,
)
from std.bit import pop_count
from std.math import exp, log
from std.memory import bitcast
from thrift import (
    BloomFilterHeader,
    ColumnMetaData,
    SplitBlockAlgorithm,
    TCompactProtocolReader,
    TCompactProtocolWriter,
    Uncompressed,
    XxHash,
)

comptime BLOOM_BLOCK_BYTES = 32

comptime MAX_BLOOM_BYTES = 128 * 1024 * 1024
"""The largest bit set written: parquet-cpp refuses to read a larger one."""

comptime DEFAULT_BLOOM_FPP = 0.01
comptime DEFAULT_BLOOM_MAX_BYTES = 1024 * 1024

comptime _SALTS = SIMD[DType.uint32, 8](
    0x47B6137B,
    0x44974D91,
    0x8824AD5B,
    0xA2B7289D,
    0x705495C7,
    0x2DF1424B,
    0x9EFC4947,
    0x5C6BFB31,
)

comptime _P1: UInt64 = 0x9E3779B185EBCA87
comptime _P2: UInt64 = 0xC2B2AE3D27D4EB4F
comptime _P3: UInt64 = 0x165667B19E3779F9
comptime _P4: UInt64 = 0x85EBCA77C2B2AE63
comptime _P5: UInt64 = 0x27D4EB2F165667C5


struct BloomFilterOptions(Copyable, Movable):
    """A bloom filter for `WriterOptions.bloom_filters` to write: which
    column, and how large the filter of each of its chunks may be."""

    var column: String
    """The leaf's dotted path as the Parquet schema spells it: `id`,
    `address.city`, `tags.list.element`."""
    var fpp: Float64
    """The false-positive rate to size for, between 0 and 1."""
    var ndv: Int
    """Distinct values to size each chunk's filter for. `0`, the default, goes
    by the chunk itself: its filter is sized for the number of values and
    then shrunk to what the distinct ones among them need."""
    var max_bytes: Int
    """The largest bit set to write. A chunk that needs more gets this much
    and a higher false-positive rate."""

    def __init__(
        out self,
        var column: String,
        *,
        fpp: Float64 = DEFAULT_BLOOM_FPP,
        ndv: Int = 0,
        max_bytes: Int = DEFAULT_BLOOM_MAX_BYTES,
    ):
        self.column = column^
        self.fpp = fpp
        self.ndv = ndv
        self.max_bytes = max_bytes

    def check(self) raises:
        """Raise unless every setting is in its range."""
        if not (self.fpp > 0.0 and self.fpp < 1.0):
            raise Error(
                String(
                    "parquet.bloom: the fpp of '",
                    self.column,
                    "' must be between 0 and 1, not ",
                    self.fpp,
                )
            )
        if self.ndv < 0:
            raise Error(
                String(
                    "parquet.bloom: the ndv of '",
                    self.column,
                    "' must not be negative",
                )
            )
        if self.max_bytes < BLOOM_BLOCK_BYTES:
            raise Error(
                String(
                    "parquet.bloom: the max_bytes of '",
                    self.column,
                    "' must be at least ",
                    BLOOM_BLOCK_BYTES,
                )
            )


def bloom_filter_bytes(ndv: Int, fpp: Float64, max_bytes: Int) -> Int:
    """The bit set size for `ndv` distinct values at `fpp`, as parquet-mr and
    parquet-cpp size it: `-8 n / ln(1 - fpp^(1/8))` bits.

    Always a power of two, rounded up from that and down to `max_bytes`: the
    format allows any number of blocks, but parquet-cpp reads no other sizes.
    """
    var limit = max_bytes if max_bytes < MAX_BLOOM_BYTES else MAX_BLOOM_BYTES
    var want = -Float64(ndv) / log(1.0 - exp(log(fpp) / 8.0))  # bytes
    var n = BLOOM_BLOCK_BYTES
    while Float64(n) < want and n * 2 <= limit:
        n *= 2
    return n


@always_inline
def _rotl(x: UInt64, r: UInt64) -> UInt64:
    return (x << r) | (x >> (64 - r))


@always_inline
def _avalanche(x: UInt64) -> UInt64:
    var h = (x ^ (x >> 33)) * _P2
    h = (h ^ (h >> 29)) * _P3
    return h ^ (h >> 32)


@always_inline
def _hash_le8(v: UInt64) -> UInt64:
    """`xxh64` of the eight little-endian bytes of `v`."""
    var h = (_P5 + 8) ^ (_rotl(v * _P2, 31) * _P1)
    return _avalanche(_rotl(h, 27) * _P1 + _P4)


@always_inline
def _hash_le4(v: UInt32) -> UInt64:
    """`xxh64` of the four little-endian bytes of `v`."""
    var h = (_P5 + 4) ^ (UInt64(v) * _P1)
    return _avalanche(_rotl(h, 23) * _P2 + _P3)


@always_inline
def _hash_16(p: ImmPointer[UInt8, _]) -> UInt64:
    """`xxh64` of sixteen bytes: a UUID, or a 16-byte decimal."""
    var w = p.unsafe_bitcast[UInt64]()
    var h = _P5 + 16
    for k in range(2):
        var v = w.unsafe_load[alignment=1](k)
        h = _rotl(h ^ (_rotl(v * _P2, 31) * _P1), 27) * _P1 + _P4
    return _avalanche(h)


@always_inline
def _block_mask(key: UInt32) -> SIMD[DType.uint32, 8]:
    """The one bit per word of a block that a hash's low half selects."""
    var bit = (SIMD[DType.uint32, 8](key) * _SALTS) >> 27
    return SIMD[DType.uint32, 8](1) << bit


struct BloomFilter(Copyable, Defaultable, Movable):
    """One column chunk's split-block bloom filter bit set."""

    var bits: List[UInt8]

    def __init__(out self):
        self.bits = List[UInt8]()

    def __init__(out self, var bits: List[UInt8]):
        self.bits = bits^

    def __init__(out self, *, copy: Self):
        self.bits = copy.bits.copy()

    def __init__(out self, *, deinit move: Self):
        self.bits = move.bits^

    def num_blocks(self) -> Int:
        return len(self.bits) // BLOOM_BLOCK_BYTES

    @staticmethod
    def sized(num_bytes: Int) raises -> Self:
        """An empty filter of `num_bytes`, a whole number of 32-byte blocks."""
        if num_bytes < BLOOM_BLOCK_BYTES or num_bytes % BLOOM_BLOCK_BYTES:
            raise Error(
                String(
                    "parquet.bloom: ",
                    num_bytes,
                    " bytes is not a whole number of blocks",
                )
            )
        return Self(List[UInt8](length=num_bytes, fill=0))

    def is_empty(self) -> Bool:
        """Has no value been inserted? A chunk with values and such a filter
        was written by something that never filled it in: its answers mean
        nothing."""
        for b in self.bits:
            if b != 0:
                return False
        return True

    @always_inline
    def _block_of(self, hash: UInt64) -> Int:
        return Int(((hash >> 32) * UInt64(self.num_blocks())) >> 32)

    def might_contain_hash(self, hash: UInt64) -> Bool:
        if self.num_blocks() == 0:
            return True
        var p = self.bits.unsafe_ptr().unsafe_offset(
            self._block_of(hash) * BLOOM_BLOCK_BYTES
        )
        var words = p.unsafe_bitcast[UInt32]().unsafe_load[
            width=8, alignment=1
        ](0)
        var mask = _block_mask(UInt32(hash & 0xFFFFFFFF))
        return (words & mask) == mask

    @always_inline
    def insert_hash(mut self, hash: UInt64):
        """Add a value by its XXH64 hash. The filter must have a block."""
        var at = self._block_of(hash) * BLOOM_BLOCK_BYTES
        var p = (
            self.bits.unsafe_ptr().unsafe_offset(at).unsafe_bitcast[UInt32]()
        )
        var words = p.unsafe_load[width=8, alignment=1](0)
        p.unsafe_store[alignment=1](
            0, words | _block_mask(UInt32(hash & 0xFFFFFFFF))
        )

    def insert_bytes(mut self, data: Span[UInt8, _]) raises:
        """Add a value by its PLAIN-encoded bytes (a byte array's without the
        length in front)."""
        self.insert_hash(xxh64(data))

    def insert_all(mut self, values: PhysBuffer) raises:
        """Add every value of a decoded `INT32`, `INT64`, `FLOAT`, `DOUBLE`,
        `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY` column."""
        if values.kind == PK_BOOL:
            raise Error("parquet.bloom: BOOLEAN columns have no bloom filters")
        var p = values.bytes.unsafe_ptr()
        if values.kind == PK_FIXED and values.width == 8:
            for i in range(values.count):
                self.insert_hash(
                    _hash_le8(
                        p.unsafe_bitcast[UInt64]().unsafe_load[alignment=1](i)
                    )
                )
        elif values.kind == PK_FIXED and values.width == 4:
            for i in range(values.count):
                self.insert_hash(
                    _hash_le4(
                        p.unsafe_bitcast[UInt32]().unsafe_load[alignment=1](i)
                    )
                )
        elif values.kind == PK_FIXED and values.width == 16:
            for i in range(values.count):
                self.insert_hash(_hash_16(p.unsafe_offset(i * 16)))
        else:
            for i in range(values.count):
                self.insert_hash(xxh64(values.value_span(i)))

    def _halved(self) -> Self:
        """The same values in half the blocks: a block's index is the top bits
        of the hash scaled by the block count, so for an even count blocks
        `2k` and `2k + 1` become block `k`."""
        var n = self.num_blocks() // 2 * BLOOM_BLOCK_BYTES
        var out = List[UInt8](length=n, fill=0)
        for at in range(n):
            var pair = at // BLOOM_BLOCK_BYTES * 2 * BLOOM_BLOCK_BYTES
            var b = pair + at % BLOOM_BLOCK_BYTES
            out[at] = self.bits[b] | self.bits[b + BLOOM_BLOCK_BYTES]
        return Self(out^)

    def false_positive_rate(self) -> Float64:
        """The chance that a value never inserted passes, from the bits set:
        over all blocks, the mean chance of hitting one set bit in each word.
        """
        var blocks = self.num_blocks()
        if blocks == 0:
            return 1.0
        var p = self.bits.unsafe_ptr().unsafe_bitcast[UInt32]()
        var total = 0.0
        for b in range(blocks):
            var set_bits = pop_count(p.unsafe_load[width=8, alignment=1](b * 8))
            total += (set_bits.cast[DType.float64]() / 32.0).reduce_mul()
        return total / Float64(blocks)

    def shrink(mut self, fpp: Float64):
        """Halve the filter for as long as its false-positive rate stays
        within `fpp`. A filter sized for a chunk's value count ends up sized
        for its distinct values."""
        while self.num_blocks() > 1 and self.num_blocks() % 2 == 0:
            var half = self._halved()
            if half.false_positive_rate() > fpp:
                return
            swap(self.bits, half.bits)

    def serialize(self) raises -> List[UInt8]:
        """The filter as a file stores it: a `BloomFilterHeader`, then the
        bit set."""
        var hdr = BloomFilterHeader()
        hdr.numBytes = Int32(len(self.bits))
        hdr.algorithm.BLOCK = SplitBlockAlgorithm()
        hdr.hash.XXHASH = XxHash()
        hdr.compression.UNCOMPRESSED = Uncompressed()
        var w = TCompactProtocolWriter()
        hdr.write(w)
        var out = w^.take()
        out.extend(Span(self.bits))
        return out^

    def might_contain_bytes(self, data: Span[UInt8, _]) raises -> Bool:
        return self.might_contain_hash(xxh64(data))

    def might_contain_string(self, text: StringSpan) raises -> Bool:
        return self.might_contain_bytes(text.as_bytes())

    def might_contain_i32(self, v: Int32) raises -> Bool:
        return self.might_contain_bytes(
            Span(_le(UInt64(bitcast[DType.uint32](v)), 4))
        )

    def might_contain_i64(self, v: Int64) raises -> Bool:
        return self.might_contain_bytes(Span(_le(bitcast[DType.uint64](v), 8)))

    def might_contain_f32(self, v: Float32) raises -> Bool:
        return self.might_contain_bytes(
            Span(_le(UInt64(bitcast[DType.uint32](v)), 4))
        )

    def might_contain_f64(self, v: Float64) raises -> Bool:
        return self.might_contain_bytes(Span(_le(bitcast[DType.uint64](v), 8)))

    def might_contain(self, value: ScalarValue) raises -> Bool:
        """Hash a `ScalarValue` the way Parquet's PLAIN encoding would."""
        if value.kind == SV_BYTES:
            return self.might_contain_bytes(Span(value.b))
        if value.kind == SV_INT:
            return self.might_contain_i64(value.i)
        if value.kind == SV_UINT:
            return self.might_contain_i64(bitcast[DType.int64](value.u))
        if value.kind == SV_FLOAT:
            return self.might_contain_f64(value.f)
        if value.kind == SV_BOOL:
            var one = List[UInt8]()
            one.append(UInt8(1) if value.i else UInt8(0))
            return self.might_contain_bytes(Span(one))
        return True


def _le(v: UInt64, n: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=n)
    for k in range(n):
        out.append(UInt8((v >> UInt64(8 * k)) & 0xFF))
    return out^


def read_bloom_filter(
    file: Span[UInt8, _], cm: ColumnMetaData
) raises -> Optional[BloomFilter]:
    """Read the bloom filter of one column chunk, or `None` if it has none."""
    if not cm.bloom_filter_offset:
        return None
    var off = Int(cm.bloom_filter_offset.value())
    if off <= 0 or off >= len(file):
        raise Error(
            String(
                "parquet.bloom: bloom filter offset ",
                off,
                " is outside the file",
            )
        )
    var end = len(file)
    if cm.bloom_filter_length:
        var length = Int(cm.bloom_filter_length.value())
        if length > 0 and off + length < end:
            end = off + length
    return parse_bloom_filter(file[off:end])


def parse_bloom_filter(data: Span[UInt8, _]) raises -> BloomFilter:
    """The bloom filter `data` begins with. Bytes after it are ignored."""
    var p = TCompactProtocolReader(data)
    var hdr = BloomFilterHeader()
    hdr.read(p)
    var start = p.offset()
    var n = Int(hdr.numBytes)
    if n < 0 or start + n > len(data):
        raise Error(
            String(
                "parquet.bloom: bit set of ",
                n,
                " byte(s) at ",
                start,
                " runs past its end",
            )
        )
    if not hdr.algorithm.BLOCK:
        raise Error("parquet.bloom: only the split-block algorithm is defined")
    if not hdr.hash.XXHASH:
        raise Error("parquet.bloom: only the XXH64 hash is defined")
    if not hdr.compression.UNCOMPRESSED:
        raise Error("parquet.bloom: compressed bloom filters are not supported")
    if n % BLOOM_BLOCK_BYTES != 0:
        raise Error(
            String(
                "parquet.bloom: bit set of ",
                n,
                " bytes is not a whole number of blocks",
            )
        )
    var bits = List[UInt8](capacity=n)
    bits.extend(data[start : start + n])
    return BloomFilter(bits^)
