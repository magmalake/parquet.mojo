# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Releases before 0.8.0 predate this file; their contents are in the commit log
(each release is one commit whose subject begins with its version).

## [Unreleased]

## [0.18.2] - 2026-12-26

### Changed

- Pins arrow-mlake-mojo 0.5.4, threads-mojo 0.8.0 and brotli-mojo 0.3.1, which call C through the [`libc`](https://github.com/magmalake/libc.mojo) package. Building from source paths needs `libc` on the include path.

## [0.18.1] - 2026-12-26

### Changed

- Pins lz4-mojo 0.3.0 and brotli-mojo 0.3.0. Every codec now decompresses in pure Mojo, and only writing BROTLI loads a C library, libbrotlienc.

## [0.18.0] - 2026-12-26

### Added

- `PureCodecs`: every codec that needs no C library, ZSTD included (#99).

### Changed

- `AllCodecs` moved here from `parquet_full` and is the default for readers and writers (#99). Building from source paths needs zstd, lz4 and brotli on the include path.

### Removed

- `parquet-full-mojo` and its `parquet_full` module; import `AllCodecs` from `parquet` (#99).

## [0.17.3] - 2026-12-25

### Changed

- Pins arrow-mlake-mojo 0.5.3, brotli-mojo 0.2.6, lz4-mojo 0.2.6.

## [0.17.2] - 2026-12-24

### Changed

- Pins zstd-mojo 0.4.5, deflate-mojo 0.3.6.

## [0.17.1] - 2026-12-24

### Changed

- Pins threads-mojo 0.7.6.

## [0.17.0] - 2026-12-23

### Added

- Writes bloom filters for the columns in `WriterOptions.bloom_filters` (`BloomFilterOptions`: `fpp`, `ndv`, `max_bytes`). None by default, and then the output is unchanged.
- `ParquetReader.bloom_filter`, and `dictionary_values` for chunks whose data pages are certainly all dictionary-encoded, with `bloom_filter_range` and `dictionary_range` for callers that fetch byte ranges.
- `ParquetReader.fetch_bloom_filters`: off, `needed_byte_ranges` leaves the projected columns' bloom filters out.

## [0.16.2] - 2026-12-21

### Changed

- Builds with pixi-build-mojo 0.3, pinned to `0.3.*`. The package stays a
  precompiled `.mojoc` (`pkg.format = "precompiled"`); 0.3 would otherwise
  ship the sources as a noarch package and reject `pkg.extra-args`.
- Pins arrow-mlake-mojo 0.5.2, threads-mojo 0.7.5, thrift-mojo 0.2.5, hashes-mojo 0.2.5, snappy-mojo 0.2.5, deflate-mojo 0.3.5, zstd-mojo 0.4.4, lz4-mojo 0.2.5, brotli-mojo 0.2.5 and bench.mojo 8f8e7a2.

## [0.16.1] - 2026-12-19

### Changed

- Pins arrow-mlake-mojo 0.5.1, brotli-mojo 0.2.4, deflate-mojo 0.3.4, hashes-mojo 0.2.4, lint-mojo 0.2.4, lz4-mojo 0.2.4, snappy-mojo 0.2.4, threads-mojo 0.7.4, thrift-mojo 0.2.4, zstd-mojo 0.4.3.

## [0.16.0] - 2026-12-07

### Added

- Reads and writes the Variant type (shredded columns unshredded on read), with a codec in `parquet.variant`.
- Writes shredded Variant columns: `parquet.variant_shred.shred_variant` with a `VariantShredding` shape.
- Shreds Variant decimals into columns of any precision, stored as INT32 up to 9 digits and INT64 up to 18; `WriterOptions.store_decimal_as_integer` does the same for plain decimal columns.

## [0.15.3] - 2026-12-02

### Changed

- Pins arrow-mlake-mojo 0.4.3, brotli-mojo 0.2.3, deflate-mojo 0.3.3, hashes-mojo 0.2.3, lint-mojo 0.2.3, lz4-mojo 0.2.3, snappy-mojo 0.2.3, threads-mojo 0.7.3, thrift-mojo 0.2.3, zstd-mojo 0.4.2.

## [0.15.2] - 2026-11-26

### Changed

- Pins arrow-mlake-mojo 0.4.2, brotli-mojo 0.2.2, deflate-mojo 0.3.2, hashes-mojo 0.2.2, lint-mojo 0.2.2, lz4-mojo 0.2.2, snappy-mojo 0.2.2, threads-mojo 0.7.2, thrift-mojo 0.2.2, zstd-mojo 0.4.0.

## [0.15.1] - 2026-11-25

### Changed

- Pins arrow-mlake-mojo 0.4.1, brotli-mojo 0.2.1, deflate-mojo 0.3.1, hashes-mojo 0.2.1, lint-mojo 0.2.1, lz4-mojo 0.2.1, snappy-mojo 0.2.1, threads-mojo 0.7.1, thrift-mojo 0.2.1, zstd-mojo 0.3.0.

## [0.15.0] - 2026-11-20

### Changed

- Pins arrow-mlake-mojo 0.4.0, brotli-mojo 0.2.0, deflate-mojo 0.3.0, hashes-mojo 0.2.0, lint-mojo 0.2.0, lz4-mojo 0.2.0, snappy-mojo 0.2.0, threads-mojo 0.7.0, thrift-mojo 0.2.0, zstd-mojo 0.2.0.

## [0.14.0] - 2026-11-14

### Changed

- **arrow-mlake-mojo 0.3.0.** `ImportedArray.into_batch`/`into_arena` (re-exported
  here) now consume the array and import without copying; imported arrays are
  read-only. Exports carry `PARQUET:field_id`. See arrow-mlake's README.

## [0.13.0] - 2026-11-06

### Added

- `WriterOptions.compression_level`: the codec's compression level, `0` (the
  default) meaning the codec's own. `parquet_full.AllCodecs` passes it to
  ZSTD (1 to 22); other codecs ignore it. It reaches the codec through a new
  `CodecSet.compress_level`, which has a default that calls `compress`, so an
  existing `CodecSet` needs no change.

## [0.12.1] - 2026-11-05

Released together with parquet-full-mojo 0.1.10, from the same commit.

### Changed

- Built against deflate-mojo 0.2.0 (streaming inflate, a faster decode loop),
  the version the registry serves.

## [0.12.0] - 2026-11-04

Released together with parquet-full-mojo 0.1.9, from the same commit.

### Added

- A streaming writer (magmalake/parquet.mojo#58). `ParquetWriter` holds
  finished row groups only until they are handed to a `ByteSink`:
  `write_batch_to(arena, roots, sink)` hands each row group over as soon as
  it is encoded, `flush_to(sink)` hands over what is ready, and
  `finish_to(sink)` writes the page indexes and footer. `ListSink` collects
  in memory and `FileSink` writes a local file; anything with
  `write_bytes(Span)` will do. `finish()` is `finish_to` into a `ListSink`
  and returns the same bytes it always did.
- `finish_to` returns a `WrittenFile`: the `FileMetaData` the footer was
  serialised from — row counts, every chunk's sizes, value counts, null
  counts, statistics and offsets — and the file's size, so a caller (an
  Iceberg `data_file`) needs not read the footer back out of the bytes.
- `WriterOptions.num_workers`: the pages of a row group are encoded on
  that many threads (`0` = one per core, `1`, the default, = the calling
  thread). It is one budget, as on the reader: a per-column plan and then
  every page of every column, each one `parallel_for`, never nested. The
  output is byte-identical at every setting. One GH Archive batch (50,000
  rows, a 180 MB JSON column, ZSTD) encodes in 81 ms on four threads
  against 200 ms on one (M4).

### Changed

- A `BYTE_ARRAY` column chunk written `PLAIN` is split into data pages by
  the bytes PLAIN writes for it (four length bytes and the value), as
  `data_page_size` always said, rather than at eight bytes a value. A
  column of 3 KB strings used to come out as one page for the whole chunk —
  180 MB for the census's JSON column — which no reader could skip into and
  no thread pool could split. Small pages compress less well: that JSON
  column is 20% bigger under ZSTD at the 1 MB default and 4% bigger at
  4 MB pages. Dictionary-encoded and fixed-width chunks page as before.
- A compressed page no longer keeps the codec's worst-case buffer:
  zstd.mojo zero-fills `ZSTD_compressBound` bytes and returns a list that
  still owns them, which held about a row group's uncompressed size again
  until the file was finished. Writing one 50,000-row GH Archive batch
  under ZSTD peaks at 463 MB instead of 828 MB (the batch itself is
  198 MB). The shredded values of a byte-array column are sized once
  rather than grown by doubling.
- The writer no longer has a public `out` buffer; `position()` is where
  the file has got to, flushed or not.

## [0.11.7] - 2026-11-03

Released together with parquet-full-mojo 0.1.8, from the same commit.

### Changed

- Built against deflate-mojo 0.1.3 (gzip, RFC 1952), the version the
  registry serves.

## [0.11.6] - 2026-11-03

Released together with parquet-full-mojo 0.1.7, from the same commit.

### Changed

- parquet-full-mojo is built against zstd-mojo 0.1.5, lz4-mojo 0.1.4 and
  brotli-mojo 0.1.4, the releases whose shims are found without
  `CONDA_PREFIX` and raise an Error instead of aborting when missing. The
  codecs environment pins the same revisions.

## [0.11.5] - 2026-11-02

Released together with parquet-full-mojo 0.1.6, from the same commit.

### Changed

- Built against arrow-mlake-mojo 0.2.1, the version the registry serves.
  0.11.4 pinned arrow-mlake 0.1.2, so a consumer resolving parquet-mojo and
  arrow-mlake-mojo from the registry got two arrow-mlake records.

## [0.11.4] - 2026-10-24

Released together with parquet-full-mojo 0.1.5, from the same commit.

### Changed

- Built with Mojo 1.2.0, against the layer-1 tins' 1.2.0
  releases. The published 0.11.3 was built with 1.1.0, whose
  precompiled `.mojoc` a 1.2.0 compiler refuses.

## [0.11.3] - 2026-10-19

Released together with parquet-full-mojo 0.1.4, from the same commit.

### Fixed

- `pixi shelf add parquet-full-mojo` (and so `iceberg-mojo`) failed to solve
  with "encountered duplicate records for lz4-shim-…_source.conda": the
  package dependencies pinned zstd, lz4, brotli, snappy, thrift, hashes,
  arrow-mlake and deflate at commits from before their 1.1.0 releases, while
  the registry adds the published commits. Every sibling is now pinned at the
  rev the registry published. No source changes.

## [0.11.2] - 2026-09-26

Released together with parquet-full-mojo 0.1.3, from the same commit.

### Changed

- Built with Mojo 1.1.0. `mojo-compiler` is pinned `==1.1.0` for the package
  build and required `>=1.1.0,<2` at run time, and the `nightly` environment
  tracks Mojo 1.2.0.dev. The published 0.11.1 was built with 1.0.0, whose
  precompiled `.mojoc` a 1.1.0 compiler refuses. `full/` is ported too.
- The codec tins re-locked to current revisions; `zstd-mojo` had been pinned
  at its first commit.

## [0.11.1] - 2026-09-11

Packaging only; no code change. Fixes `pixi shelf add parquet-full-mojo`,
which could not install at all.

Two publishing rules for a repository with more than one tin, both learned the
hard way here:

**Every tin in the repo publishes at the same commit.** `full/` reaches the
root as `parquet-mojo = { path = ".." }`, which pixi resolves to
`git+…/parquet.mojo?rev=<the commit full was published at>`. When the registry
pins `parquet-mojo` at a *different* commit, a consumer gets two source records
for one package and the solve fails with `encountered duplicate records for
parquet-mojo-0.11.0-h60d57d3_0_source.conda`. 0.11.1 and parquet-full-mojo
0.1.2 publish together from one commit, so the two revs agree.

**An in-repo path dependency is not a registry tin.** `parquet-mojo` is gone
from `full/shelf.toml`'s `tins` list — listing it made `shelf add` pin it
separately, which is the same collision from the other direction. `zstd.mojo`
does not list its in-repo shim either; this is that convention.

Also: parquet-full-mojo **0.1.0 and 0.1.1 should not be used.** 0.1.0 was
published by a `shelf` that did not send the subdirectory and resolves for
nobody; 0.1.1 recorded the subdirectory but still collided with the root
package's rev.


## [0.11.0] - 2026-09-11

Two dependency changes, both about what reading a Parquet file should oblige
you to build. Neither touches a Parquet API, codec behaviour or file output.

### Apache Avro is gone from the dependency list

The raw DEFLATE ([RFC 1951](https://www.rfc-editor.org/rfc/rfc1951)) behind the
`GZIP` codec had lived in `avro.mojo` since Avro's `deflate` block codec needed
it first, so every consumer of this tin resolved `avro-mojo` for one `inflate`.
It now has its own tin, [deflate.mojo](https://github.com/magmalake/deflate.mojo)
— still pure Mojo, still no FFI.

- `avro-mojo` is gone from `[package.host-dependencies]` and
  `[package.run-dependencies]`; `deflate-mojo` takes its place.
- Building from **source paths** swaps `-I ../avro.mojo/src` for
  `-I ../deflate.mojo/src`. The test suite keeps `-I ../avro.mojo/src`, because
  `tests/oracle.mojo` parses the oracle JSON with `avro.json`; nothing under
  `src/` does.

### The FFI codecs are a separate tin (breaking)

`ZSTD`, `BROTLI`, `LZ4_RAW` and the legacy Hadoop-framed `LZ4` — and with them
libzstd, libbrotli, liblz4 and the three cmake shims that dlopen them — are now
**`parquet-full-mojo`**, published from [`full/`](full) of this same repository.
`parquet-mojo` reads and writes Parquet with `UNCOMPRESSED`, `SNAPPY` and
`GZIP`, and links no third-party C at all.

`CodecSet` already made the codecs a compile-time choice; this carries that
choice up into the package graph, so a consumer who never needs ZSTD never
resolves or builds the C libraries either.

- **`parquet.ext_full` is now the `parquet_full` package.** One line:

  ```mojo
  from parquet_full import AllCodecs    # was: from parquet.ext_full import AllCodecs
  ```

- **`pixi shelf add parquet-mojo` no longer brings the FFI codecs.** A reader
  that meets one of them raises and names `AllCodecs`, as it always has for a
  `DefaultCodecs` reader. **If you read Parquet you did not write, you almost
  certainly want `pixi shelf add parquet-full-mojo`** — ZSTD is the common
  case, Iceberg's default included.
- Building from **source paths** needs `-I full/src` (or
  `-I ../parquet.mojo/full/src`) for `parquet_full`.

Both tins live on one commit and move together: `full/` depends on the root as
`parquet-mojo = { path = ".." }`, so there is no re-pinning between them and no
second repository, CI matrix or release. This needs mojoshelf's subdirectory
support (mojoshelf/mojoshelf#18).

## [0.9.1] - 2026-09-08

Builds on September nightlies again. 0.9.0 shipped with `nightly` and `gpu`
capped below `26.6.0.dev2026090105`, because threads-mojo reached the atomics
through compiler intrinsics that stopped parsing there. threads-mojo 0.5.0
moved onto `std.atomic`, so the cap is gone and both environments now take
`>=26.6.0.dev2026090705`.

Building from **source paths** needs one more include beside
`-I ../threads.mojo/src`: the compat directory holding the one line that
differs between Mojo 1.0.0 and nightly. This repository sets `$THREADS_COMPAT`
per feature, so no task names a toolchain. Consumers of the published tin need
nothing.

## [0.9.0] - 2026-09-08

The Arrow layer is no longer here. `ArrayData`, `ArrayArena`, `RecordBatch` and
both directions of the C Data Interface now live in
[arrow-mlake-mojo](https://mojoshelf.org/tins/arrow-mlake-mojo), which this tin
depends on; `parquet.arrow`, `parquet.carrow` and `parquet.carrow_import` are
re-export shims, so **no import path a consumer writes today changes**. That was
verified by running iceberg-mojo's full 203-test suite against this release with
no source edits at all.

Consumers building from **source paths** need one addition —
`-I ../arrow-mlake.mojo/src` — because a `-I` list has to name every package it
resolves. Consumers taking the published tin need nothing: it arrives as a run
dependency.

### Fixed
- **`mojo format` works again, and CI now gates on it.** Thirteen of this
  repo's files could not be formatted at all: the formatter aborted with
  `'_python_symbols' object has no attribute 'old_comptime_assert_stmt'`, on
  both toolchains, including files no recent change had touched. It was a
  defect in the formatter rather than anything about the code — the same files
  come back unchanged from a nightly at or after `26.6.0.dev2026090705`, which
  the lock now resolves. `format-check` runs on the nightly leg of CI; it
  cannot run on stable, which is pinned to Mojo 1.0.0 and still carries the
  bug. The formatter lives in its own `fmt` environment because the build
  environments had to be **capped below `26.6.0.dev2026090105`** in the same
  breath: `threads.mojo`'s `atomic.mojo` stopped compiling above it with
  `invalid MLIR attribute: expected '<'`, so moving one compiler to fix
  formatting broke every environment that builds against the sibling source
  paths. `mojo format` only parses, so the two can and now do move separately.

### Changed
- **The Arrow layer moved to
  [arrow-mlake.mojo](https://github.com/magmalake/arrow-mlake.mojo)**, and this
  library now depends on it. `ArrayData`, `ArrayArena`, `ArrowType`, the `AT_*`
  tags, the bitmap and unaligned-load helpers, both directions of the C Data
  Interface and `RecordBatch` all left `src/parquet`. The Arrow memory layout
  is not Parquet's; it lived here only because this is where it was first
  needed, and it moved out when `lancedb.mojo` needed the same C Data Interface
  and taking `parquet-mojo` for it would have turned a binding with no tin
  dependencies at all into one with nine, three of them compression codecs and
  one a Thrift implementation it would never execute.
  - **No consumer source has to change.** `parquet.arrow`, `parquet.carrow` and
    `parquet.carrow_import` are re-export shims, and `RecordBatch` and the
    `array_*` kernels are re-exported from `parquet` and `parquet.reader`
    alike, so `from parquet.arrow import ArrayData` and
    `from parquet.reader import RecordBatch` both still resolve to the same
    types. iceberg-mojo 0.7.2 builds against this unchanged, and its 203 tests
    pass.
  - A consumer that takes `parquet-mojo` as a tin gets `arrow-mlake-mojo` as a
    run dependency. A consumer that puts sources on the include path must add
    **`-I ../arrow-mlake.mojo/src`**; that is the one thing this change asks
    for.
  - `pixi run verify-c-import` and `tools/carrow_import.mojo` /
    `tools/produce_c_data.py` moved too — the pyarrow-as-producer gate belongs
    with the importer it gates. `verify-c` (pyarrow reading *our* export) stays
    here, because what it exercises is the Parquet decoder feeding the export.
  - Six unit tests went with the code: the format-string round trip, the
    formats we refuse, the struct-to-`RecordBatch` unwrap and the three
    `ArrowArrayStream` tests. What stays is the integration half — every column
    of every Parquet fixture exported and imported back — which is coverage of
    the decoder as much as of the interface. 101 tests here, 34 there.

### Added
- **The import half of the Arrow C Data Interface** (`parquet.carrow_import`).
  `parquet.carrow` could only ever hand arrays *out*; nothing could read a C
  `ArrowSchema`/`ArrowArray` back in, which meant no C or Rust producer could
  hand Arrow data into this stack — not DuckDB, not Arrow Flight, not an ADBC
  driver, and not LanceDB, whose analytical scan was blocked on exactly this.
  - `import_c(arena, array, schema)` copies one foreign array and everything
    under it into an `ArrayArena` and returns its root, in DFS **pre-order** —
    the order the exporter walks on the way out, so `export → import → export`
    reproduces the arena's shape and not merely its numbers.
  - `import_batch_c` unwraps a `+s` root into a `RecordBatch`, one column per
    field.
  - `ImportedArray` and `ImportedStream` own what a producer moved to them and
    implement the consumer's half of the release convention: the root is
    released exactly once, children never on their own, and a released struct
    is recognised by its null `release` pointer. `ImportedStream` drives
    `ArrowArrayStream` — `get_schema`, then `get_next` until a released array
    ends the stream, with `get_last_error` carried into the raise so a failed
    scan is not mistaken for a short one — and releases each batch as soon as
    it has been copied, so a long scan holds one batch of producer memory
    rather than the whole stream.
  - A producer's `offset` is honoured by materialising the window it names,
    for validity bitmaps (re-packed bit by bit when the start is unaligned),
    values, offsets, and recursively for the children a list's offsets point
    into. `ArrayData` has no offset field, so this is the only faithful
    reading of a sliced array.
  - **Nothing about a producer is trusted.** `n_buffers` is checked against
    the format string, `n_children` against the type, offsets for
    monotonicity and against the length of the child they index into, and
    metadata counts before they are used as loop bounds. Every format string
    this library cannot name raises **carrying the string**: unions, run-end
    encoding, list views, fixed-size lists, string views, `date64`,
    durations, intervals, decimal256 and dictionary-encoded arrays. The
    interface carries no buffer *sizes*, so a truncated `utf8` data buffer is
    undetectable by construction; that limit is documented rather than
    papered over.
  - Importing **copies**, because `ArrayData` owns its buffers. On a
    19-column, 65 536-row NYC-taxi batch (8.98 MB of Arrow buffers) that is
    2.2 ms at p50 and 2.4 ms at p90 — about 4 GB/s, and 6.6% of what decoding
    the same batch out of Parquet costs. A borrowing `ArrayData` would avoid
    it but changes the type every other module reads, and the measurement
    says it would be buying a rounding error.
- `pixi run verify-c-import` — **pyarrow as the producer**.
  `tools/produce_c_data.py` builds 63 cases, `_export_to_c`s them into ctypes
  storage and hands them to `tools/carrow_import.mojo`: every primitive width,
  utf8 and binary in both offset widths, `bool`, `null`, decimals, dates,
  times, timestamps with and without a zone, the four nested shapes, empty and
  all-null arrays, 24 slices at unaligned starts, a `RecordBatchReader` as an
  `ArrowArrayStream`, and two malformed producers. Each array is checked both
  on the type we parsed its format string into and by re-exporting it for
  pyarrow to compare. Runs in the `pyarrow parity` CI job.
- 14 tests in `tests/test_parquet.mojo` and the helpers in
  `tests/carrow_check.mojo`, including a hand-written C `ArrowArrayStream`
  producer. The round trip is compared on **values and arena layout
  separately**: a walk from the root cannot see a consistently permuted arena
  — the trap `tests/fingerprint.mojo` records — so `assert_preorder` checks
  the arena's own numbering, and `permuted_arena` is the negative control that
  shows the walk missing what the layout check catches. Three more negative
  controls corrupt an exported values byte, validity bit and offset and assert
  the comparison fails.

### Changed
- `parquet.carrow.n_buffers_for_type` splits the buffer count out of
  `n_buffers_for`, so the export and the import's validation read it from one
  place.

## [0.8.0] - 2026-09-07

A projected scan reads only the bytes it needs. On the eight-query
[taxibench](https://github.com/magmalake/taxibench.example) suite, through
iceberg-mojo, the single-threaded total went from 4054 ms to 3225 ms and the
ten-thread total from 1540 ms to 906 ms. The query that projects all nineteen
columns does not move, which is the check that this is a projection effect and
not an artefact.

Two null results came with it, and they are worth as much as the change: the
decoder itself had **no headroom worth taking** — column-for-column it is
already about 8.5% cheaper than pyarrow's — and neither late materialisation
nor the page index was worth building, because Arrow's own scanner does the
first not at all and ignores the second, and these files carry no page index
to read.

### Added
- **`ParquetReader.open_projected(path, columns)` — read only the bytes the
  projection needs.** `open` slurps the whole file, which is right when a
  caller wants all of it and pure waste when it does not. Four columns out of
  nineteen on a 60 MiB NYC-taxi file is 13 MiB of column chunks; reading the
  other 47 MiB cost **more than decompressing the 13** (`read_table` on that
  file: 13.8 ms → 7.7 ms for one column, 32.5 ms → 26.6 ms for four, p50 of
  five). The buffer is still the file's full length — Parquet addresses pages
  by absolute offset, so a sparse buffer decodes exactly as the whole file
  does — but the gap is left *uninitialised* rather than zeroed, so those
  pages are never faulted in. Zero-filling instead gives most of the saving
  back. The returned reader is projected already and must not be re-projected.
- **`ParquetReader.needed_byte_ranges()`** — the `(offset, length)` runs the
  current projection and row-group selection will actually read, coalesced and
  in file order. This is the piece a reader over a network wants: it turns
  "download the object" into one range request per run of wanted chunks.
  `iceberg-mojo` uses it with its own `FileIO`. The list covers each projected
  column chunk, the `ColumnIndex` and `OffsetIndex` of **every** column (page
  pruning reads the index of whatever the predicate names, which need not be a
  projected column), and a bloom filter when the file records its length.
- **`footer_start_of` / `footer_only_buffer` / `ParquetReader.fill_range`** —
  the same idea for a caller that owns its I/O: locate the footer from a
  file's last 8 bytes, build the file-length buffer that holds only the
  footer, resolve a projection against a reader over it, then write the
  fetched chunks in. Anything unexpected about the footer reports it rather
  than guessing, so the whole path is an optimisation and never a correctness
  condition.
- `bench/profile_scan.mojo` (`pixi run -e codecs profile-scan`) — a per-stage
  profile of a *projected* scan over a real file, with the bytes each stage
  moved and the bandwidth that implies printed beside the time, because a
  stage already at memory bandwidth cannot be made faster, only skipped. It
  also times `open` against `open_projected` on the same projection, having
  first checked the two agree on the row count.
