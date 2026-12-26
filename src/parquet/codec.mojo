"""Page compression codecs.

`ParquetReader` and `ParquetWriter` are parametrised on a `CodecSet`, a
compile-time table of page codecs, exactly like `avro.mojo`'s block codecs.
The default, `AllCodecs`, is every codec the Parquet spec defines:

| codec | where it comes from |
|---|---|
| `UNCOMPRESSED` | — |
| `SNAPPY` | `snappy.mojo`, pure Mojo |
| `GZIP` | `deflate.mojo`, pure Mojo, with the gzip wrapper parsed here |
| `ZSTD` | `zstd.mojo`, pure Mojo |
| `BROTLI` | `brotli.mojo`, which dlopens libbrotli on first use |
| `LZ4_RAW`, legacy `LZ4` | `lz4.mojo`, which dlopens liblz4 on first use |

`PureCodecs` is the first four rows, for a program that must never load a C
library. A reader on it that meets one of the others raises a message naming
the codec; every other column of that file still reads.
"""

import brotli
import lz4
import zstd
from deflate import deflate, inflate, inflate_at
from hashes import crc32
from snappy import (
    compress as snappy_compress,
    decompress_into as snappy_decompress_into,
    uncompressed_length as snappy_uncompressed_length,
)
from thrift import CompressionCodec


trait CodecSet:
    """A compile-time table of Parquet page decompressors."""

    @staticmethod
    def supports(codec: Int32) -> Bool:
        """Whether this set can decompress `CompressionCodec` value `codec`."""
        ...

    @staticmethod
    def decompress[
        page_origin: ImmOrigin, scratch_origin: MutOrigin
    ](
        codec: Int32,
        data: Span[UInt8, page_origin],
        uncompressed_size: Int,
        ref[scratch_origin] scratch: List[UInt8],
    ) raises -> Span[UInt8, origin_of(page_origin, scratch_origin)].Immutable:
        """Decompress one page body, borrowing rather than allocating.

        The result is *a view*, never a fresh buffer. For `UNCOMPRESSED` it is
        `data` itself — the page's own bytes inside the file, handed back
        untouched, which is what `SerializedPageReader::DecompressIfNeeded`
        does in parquet-cpp. For every other codec it is `scratch`, the
        caller's one decompression buffer per column chunk, grown in place and
        never shrunk — parquet-cpp's `decompression_buffer_`, resized with
        `shrink_to_fit=false` (`column_reader.cc:564`).

        **Lifetime contract — the span is valid only until the next call that
        passes the same `scratch`.** That call overwrites the buffer and may
        reallocate it, so a span held across a page boundary reads another
        page's bytes. parquet-cpp documents the same rule at
        `column_reader.cc:251`: the previous page is invalidated by
        `NextPage()`. Copy out anything that has to outlive the page —
        `decode_plain_into` and its neighbours already do, which is why a
        dictionary page survives the data pages decompressed after it.

        Mojo's origins cannot make the compiler enforce that. The returned
        origin is the union of the file's and the scratch buffer's, so both are
        kept alive for as long as the span is and it can never dangle, but Mojo
        does not treat an outstanding immutable view as blocking a later
        mutation the way an exclusivity checker would — a held span is a wrong
        answer, not a compile error. So the rule is a contract, and
        `test_a_page_span_is_only_valid_until_the_next_page` is what states it.

        `uncompressed_size` is the page header's declared decompressed length,
        which for Brotli and raw LZ4 is the only size there is.
        """
        ...

    @staticmethod
    def compress(codec: Int32, data: Span[UInt8, _]) raises -> List[UInt8]:
        """Compress one page body. Used by `parquet.writer`."""
        ...

    @staticmethod
    def compress_level(
        codec: Int32, data: Span[UInt8, _], level: Int
    ) raises -> List[UInt8]:
        """`compress` at an explicit compression level, which is what
        `WriterOptions.compression_level` asks for. `0` means the codec's
        default. A set that has no notion of levels needs nothing: this
        default ignores `level` and calls `compress`."""
        return Self.compress(codec, data)


def copy_of(data: Span[UInt8, _]) -> List[UInt8]:
    var out = List[UInt8](capacity=len(data))
    out.extend(data)
    return out^


def page_span[origin: ImmOrigin](data: Span[UInt8, _]) -> Span[UInt8, origin]:
    """Re-label `data` with the origin `CodecSet.decompress` returns.

    Its two answers live in different places — the file for an uncompressed
    page, the caller's scratch buffer for a compressed one — and the declared
    return type is the union of those two origins, which keeps both alive for
    as long as the span is. Neither branch can produce that union type on its
    own, hence this one narrow re-labelling, and it is a no-op at run time: the
    same pointer and length.

    Sound because the union outlives either input, so the origin stamped on is
    never longer-lived than the one the bytes actually have.
    """
    return Span[UInt8, origin](
        unsafe_ptr=Pointer[UInt8, origin](
            unsafe_from_address=Int(data.unsafe_ptr())
        ),
        length=len(data),
    )


def sized_scratch[
    origin: MutOrigin
](ref[origin] scratch: List[UInt8], n: Int) -> Span[
    UInt8, origin_of(scratch[0])
]:
    """`scratch`, resized to exactly `n` bytes and ready to be written over.

    Grows in place and never shrinks the allocation, which is what
    `Resize(uncompressed_len, /*shrink_to_fit=*/false)` buys parquet-cpp: after
    the first page of a chunk, a page no larger than the biggest one so far
    costs no allocation at all. The bytes are left uninitialised rather than
    zeroed — a decompressor writes every one of them, and a memset per page
    would be most of what this commit is trying to remove.
    """
    scratch.resize(unsafe_uninit_length=n)
    return Span(scratch)


def codec_name(codec: Int32) -> String:
    return CompressionCodec(codec).name()


def unsupported_codec(codec: Int32) -> Error:
    return Error(
        String(
            "parquet: page codec ",
            codec_name(codec),
            " is not supported by this CodecSet; see parquet.AllCodecs",
        )
    )


def _inflate_one_member(
    data: Span[UInt8, _], start: Int, mut out: List[UInt8]
) raises -> Int:
    """Inflate the gzip member at `start`, appending it to `out`.

    Returns the offset just past the member's 8-byte CRC32/ISIZE trailer,
    which is where the next member begins if there is one.
    """
    if start + 18 > len(data):
        raise Error("parquet.gzip: truncated gzip member")
    if data[start + 2] != 8:
        raise Error(
            String(
                "parquet.gzip: unsupported compression method ", data[start + 2]
            )
        )
    var flags = data[start + 3]
    var pos = start + 10
    if (flags & 0x04) != 0:  # FEXTRA
        if pos + 2 > len(data):
            raise Error("parquet.gzip: truncated FEXTRA")
        var xlen = Int(data[pos]) | (Int(data[pos + 1]) << 8)
        pos += 2 + xlen
    if (flags & 0x08) != 0:  # FNAME
        while pos < len(data) and data[pos] != 0:
            pos += 1
        pos += 1
    if (flags & 0x10) != 0:  # FCOMMENT
        while pos < len(data) and data[pos] != 0:
            pos += 1
        pos += 1
    if (flags & 0x02) != 0:  # FHCRC
        pos += 2
    if pos >= len(data):
        raise Error("parquet.gzip: gzip header runs past the page")
    var end = 0
    var body = inflate_at(data[pos:], end)
    out.extend(Span(body))
    # `end` is relative to the slice; + 8 steps over CRC32 and ISIZE.
    return pos + end + 8


def gunzip(data: Span[UInt8, _]) raises -> List[UInt8]:
    """Strip a gzip (RFC 1952) wrapper and inflate the DEFLATE stream inside.

    Parquet's `GZIP` codec is gzip-framed, not a bare DEFLATE stream, so the
    10-byte header and its optional extra/name/comment/CRC fields have to come
    off first. A zlib (RFC 1950) stream is accepted too — some writers emit
    one — and so is a bare DEFLATE stream.

    A gzip stream may be several members concatenated (RFC 1952 §2.2), and a
    page written that way decodes to the members joined in order. Stopping at
    the first one silently loses the rest, so the members are looped over here.
    """
    var out = List[UInt8]()
    gunzip_into(data, out)
    return out^


def gunzip_into(data: Span[UInt8, _], mut out: List[UInt8]) raises:
    """`gunzip` into a buffer the caller already has, replacing its contents.

    The gzip-framed path — every `GZIP` page a Parquet writer emits — inflates
    each member onto the end of `out`, so a decompression buffer reused across
    a chunk keeps whatever capacity it has already grown. The zlib and bare
    DEFLATE fallbacks hand `out` a buffer `inflate` allocated: neither shape
    comes out of a Parquet writer, and neither is worth a second copy to keep
    the growth in place.
    """
    out.clear()
    if len(data) >= 2 and data[0] == 0x1F and data[1] == 0x8B:
        var at = 0
        while at < len(data):
            # Trailing NUL padding after the last member is legal and some
            # writers emit it; anything else that is not a header is corrupt.
            if data[at] == 0:
                at += 1
                continue
            if at + 2 > len(data) or data[at] != 0x1F or data[at + 1] != 0x8B:
                raise Error(
                    "parquet.gzip: trailing bytes are not a gzip member"
                )
            at = _inflate_one_member(data, at, out)
        return
    if (
        len(data) >= 2
        and (data[0] & 0x0F) == 8
        and ((UInt16(data[0]) * 256 + UInt16(data[1])) % 31) == 0
    ):
        # RFC 1950 zlib wrapper: 2-byte header, 4-byte Adler-32 trailer.
        out = inflate(data[2 : len(data) - 4])
        return
    out = inflate(data)


def gzip_wrap(data: Span[UInt8, _]) raises -> List[UInt8]:
    """Wrap a DEFLATE stream in the gzip (RFC 1952) framing Parquet's `GZIP`
    codec expects: a 10-byte header, then the deflate bits, then the CRC32 of
    the *uncompressed* data and its length modulo 2^32."""
    var out = List[UInt8]()
    out.append(0x1F)
    out.append(0x8B)
    out.append(8)  # deflate
    out.append(0)  # no optional fields
    for _ in range(4):
        out.append(0)  # mtime
    out.append(0)  # no extra flags
    out.append(0xFF)  # unknown OS
    out.extend(Span(deflate(data)))
    var sum = crc32(data)
    for k in range(4):
        out.append(UInt8((sum >> UInt32(8 * k)) & 0xFF))
    var n = UInt32(len(data) & 0xFFFFFFFF)
    for k in range(4):
        out.append(UInt8((n >> UInt32(8 * k)) & 0xFF))
    return out^


struct PureCodecs(CodecSet):
    """`UNCOMPRESSED`, `SNAPPY`, `GZIP` and `ZSTD` — pure Mojo, no shared
    libraries."""

    @staticmethod
    def supports(codec: Int32) -> Bool:
        return (
            codec == CompressionCodec.UNCOMPRESSED.value
            or codec == CompressionCodec.SNAPPY.value
            or codec == CompressionCodec.GZIP.value
            or codec == CompressionCodec.ZSTD.value
        )

    @staticmethod
    def decompress[
        page_origin: ImmOrigin, scratch_origin: MutOrigin
    ](
        codec: Int32,
        data: Span[UInt8, page_origin],
        uncompressed_size: Int,
        ref[scratch_origin] scratch: List[UInt8],
    ) raises -> Span[UInt8, origin_of(page_origin, scratch_origin)].Immutable:
        comptime O = origin_of(origin_of(page_origin, scratch_origin))
        match codec:
            case == CompressionCodec.UNCOMPRESSED.value:
                return page_span[O](data)
            case == CompressionCodec.SNAPPY.value:
                # The block's own varint header, not the page header's number:
                # `decompress_into` needs the length the stream itself declares.
                var n = snappy_uncompressed_length(data)
                var wrote = snappy_decompress_into(
                    data, sized_scratch(scratch, n)
                )
                return page_span[O](Span(scratch)[:wrote])
            case == CompressionCodec.GZIP.value:
                gunzip_into(data, scratch)
                return page_span[O](Span(scratch))
            case == CompressionCodec.ZSTD.value:
                var size = zstd.frame_content_size(data)
                if size:
                    var wrote = zstd.decompress_into(
                        data, sized_scratch(scratch, size.value())
                    )
                    return page_span[O](Span(scratch)[:wrote])
                # A frame streamed with no pledged size carries nothing to size the
                # buffer from, so this one grows its own.
                scratch = zstd.decompress(data)
                return page_span[O](Span(scratch))
            case _:
                raise unsupported_codec(codec)

    @staticmethod
    def compress(codec: Int32, data: Span[UInt8, _]) raises -> List[UInt8]:
        return Self.compress_level(codec, data, 0)

    @staticmethod
    def compress_level(
        codec: Int32, data: Span[UInt8, _], level: Int
    ) raises -> List[UInt8]:
        match codec:
            case == CompressionCodec.UNCOMPRESSED.value:
                return copy_of(data)
            case == CompressionCodec.SNAPPY.value:
                return snappy_compress(data)
            case == CompressionCodec.GZIP.value:
                return gzip_wrap(data)
            case == CompressionCodec.ZSTD.value:
                if level > 0:
                    return zstd.compress(data, level=level)
                return zstd.compress(data)
            case _:
                raise unsupported_codec(codec)


struct AllCodecs(CodecSet):
    """`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`, `BROTLI`, `LZ4_RAW` and legacy
    `LZ4` — every codec the Parquet spec defines."""

    @staticmethod
    def supports(codec: Int32) -> Bool:
        return (
            PureCodecs.supports(codec)
            or codec == CompressionCodec.BROTLI.value
            or codec == CompressionCodec.LZ4_RAW.value
            or codec == CompressionCodec.LZ4.value
        )

    @staticmethod
    def decompress[
        page_origin: ImmOrigin, scratch_origin: MutOrigin
    ](
        codec: Int32,
        data: Span[UInt8, page_origin],
        uncompressed_size: Int,
        ref[scratch_origin] scratch: List[UInt8],
    ) raises -> Span[UInt8, origin_of(page_origin, scratch_origin)].Immutable:
        comptime O = origin_of(origin_of(page_origin, scratch_origin))
        match codec:
            case == CompressionCodec.BROTLI.value:
                # Brotli records no uncompressed size anywhere in the stream, so
                # the page header's is the only one there is.
                var wrote = brotli.decompress_into(
                    data, sized_scratch(scratch, uncompressed_size)
                )
                return page_span[O](Span(scratch)[:wrote])
            case == CompressionCodec.LZ4_RAW.value:
                # A raw LZ4 block: the uncompressed size comes from the page header.
                var wrote = lz4.decompress_block_into(
                    data, sized_scratch(scratch, uncompressed_size)
                )
                return page_span[O](Span(scratch)[:wrote])
            case == CompressionCodec.LZ4.value:
                # The deprecated `LZ4` codec never pinned its framing down, so
                # files in the wild carry either the Hadoop wrapper — repeated
                # <big-endian uncompressed size><big-endian block size><block> —
                # or a bare LZ4 block with no wrapper at all. Nothing in the file
                # says which, so the only way to tell is to try the wrapper and
                # fall back. parquet-testing ships one of each.
                #
                # `lz4.mojo` has no `decompress_hadoop_into`, so the wrapped shape
                # allocates. It is the deprecated codec on the fallback path of a
                # codec no current writer emits; adding an entry point to the tin
                # for it would cost more than it saves.
                try:
                    scratch = lz4.decompress_hadoop(data, uncompressed_size)
                    return page_span[O](Span(scratch))
                except:
                    var wrote = lz4.decompress_block_into(
                        data, sized_scratch(scratch, uncompressed_size)
                    )
                    return page_span[O](Span(scratch)[:wrote])
            case _:
                return PureCodecs.decompress(
                    codec, data, uncompressed_size, scratch
                )

    @staticmethod
    def compress(codec: Int32, data: Span[UInt8, _]) raises -> List[UInt8]:
        return Self.compress_level(codec, data, 0)

    @staticmethod
    def compress_level(
        codec: Int32, data: Span[UInt8, _], level: Int
    ) raises -> List[UInt8]:
        match codec:
            case == CompressionCodec.BROTLI.value:
                # Quality 5, not libbrotli's default of 11: at 11 the encoder runs
                # at single-digit MB/s, which would make a Brotli write two orders
                # of magnitude slower than a ZSTD one for a few percent of size.
                return brotli.compress(data, quality=5)
            case == CompressionCodec.LZ4_RAW.value:
                return lz4.compress_block(data)
            case _:
                return PureCodecs.compress_level(codec, data, level)


comptime DefaultCodecs = AllCodecs
"""What `ParquetReader` and `ParquetWriter` use when no set is named."""
