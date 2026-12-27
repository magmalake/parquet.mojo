# parquet.mojo

[![Mojo Forge](https://img.shields.io/badge/Mojo_Forge-parquet-0ea5e9)](https://prefix.dev/channels/mojo-forge/packages/parquet) [![Used by](https://mojourney.dev/badge/magmalake/parquet.mojo/used-by.svg)](https://mojourney.dev/repos/magmalake/parquet.mojo#used-by) [![Mojo version](https://mojourney.dev/badge/magmalake/parquet.mojo/mojo.svg)](https://mojourney.dev/repos/magmalake/parquet.mojo)

[![CI](https://github.com/magmalake/parquet.mojo/actions/workflows/ci.yml/badge.svg)](https://github.com/magmalake/parquet.mojo/actions/workflows/ci.yml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

> Part of [**magmalake**](https://magmalake.org) — data lake building blocks in Mojo.

**The first native Apache Parquet decoder in [Mojo](https://www.modular.com/mojo).**
Every other Mojo dataframe today shells out to PyArrow through the Python
interpreter to read a Parquet file. This one does not: it reads the footer, the
page headers, the levels and the values itself, and hands the result back as
Arrow arrays over the **Arrow C Data Interface**.

```mojo
from parquet import ParquetReader

var r = ParquetReader.open("part-0.parquet")
r.select_columns(["id", "name"])
var t = r.read_table()
print(t.num_rows, "rows,", t.num_columns(), "columns")

var ids = t.column_i64(0)        # (values, validity)
for i in range(len(ids[0])):
    if ids[1][i]:
        print(ids[0][i])
```

## What it does

* **Reads any Parquet file** pyarrow 25 can write: every physical and logical
  type, every encoding, v1 and v2 data pages, dictionary pages, page CRC32s,
  multiple row groups and multiple pages per chunk.
* **Rebuilds nested data** — lists, lists of lists, maps and structs — from
  definition and repetition levels, including the two-level backward-compatible
  list layouts old writers produced.
* **Projects** by column name, by dotted leaf path, or by **Parquet field id**,
  which is what Apache Iceberg needs for schema evolution.
* **Skips row groups and pages** whose statistics or `ColumnIndex` bounds
  prove no row can match a `column op literal` predicate, and **probes bloom
  filters** for equality.
* **Exports Arrow** over the C Data Interface, with a real `release` callback —
  `pyarrow.Array._import_from_c` takes the result directly.
* **Imports Arrow** over the same interface, including `ArrowArrayStream` — a
  scan out of DuckDB, an ADBC driver, LanceDB or pyarrow arrives as an
  `ArrayData` or a `RecordBatch`.
* **Writes Parquet** back out — `PLAIN` and `RLE_DICTIONARY`, all the codecs,
  statistics, field ids, a page index and, for the columns you name, bloom
  filters — and pyarrow reads what it writes.
* **Reads and writes Variant**, the semi-structured type of Parquet and
  Iceberg v3: shredded columns are reassembled on read, and `parquet.variant`
  decodes, inspects, renders and builds the binary encoding (see
  [Variant](#variant)).

## Install

`parquet` is on [Mojo Forge](https://forge.mojolang.org), prebuilt for macOS (Apple silicon) and Linux (x86-64). It needs exactly Mojo 1.3.0:

```sh
pixi init app -c conda-forge -c https://conda.modular.com/max -c https://forge.mojolang.org && cd app
pixi add "mojo-compiler==1.3.0" \
    "https://forge.mojolang.org::parquet" \
    "https://forge.mojolang.org::brotli" \
    "https://forge.mojolang.org::lz4" \
    "https://forge.mojolang.org::snappy" \
    "https://forge.mojolang.org::thrift"
```

Name all of them, with the `https://forge.mojolang.org::` part: conda-forge has other packages called
`brotli`, `lz4`, `snappy` and `thrift`, and pixi looks for those there
otherwise ([rattler#3458](https://github.com/conda/rattler/issues/3458)).

[mojoshelf](https://mojoshelf.org) has `parquet-mojo` 0.17.3, which `pixi shelf add parquet-mojo`
builds from source. Newer versions are only on Mojo Forge. Use one or the other in a project: they install
the same files.

This reads and writes every codec in the Parquet spec. If you used
`parquet-full-mojo`, switch to this package and write
`from parquet import AllCodecs`, or drop the parameter: it is the default.

As a dependency declaration:

```toml
[dependencies]
parquet-mojo = { git = "https://github.com/magmalake/parquet.mojo" }
```

The compiled package `.mojoc` is built with Mojo 1.3.0 and loads
only in that compiler. A consumer on any other Mojo should put the source on
the include path instead and check the sibling tins out next to it:

```console
mojo build app.mojo \
    -I ../parquet.mojo/src -I ../arrow-mlake.mojo/src -I ../memory-region.mojo/src \
    -I ../thrift.mojo/src -I ../hashes.mojo/src -I ../snappy.mojo/src \
    -I ../deflate.mojo/src -I ../zstd.mojo/src -I ../lz4.mojo/src -I ../brotli.mojo/src \
    -I ../threads.mojo/src -I ../threads.mojo/compat -I ../libc.mojo/src
```

The dependencies are pure Mojo, apart from the one noted at the end:
[arrow-mlake.mojo](https://github.com/magmalake/arrow-mlake.mojo) for the Arrow
memory layout and the C Data Interface,
[thrift.mojo](https://github.com/magmalake/thrift.mojo) for the metadata,
[hashes.mojo](https://github.com/magmalake/hashes.mojo) for page CRC32 and the
bloom filters' XXH64, [snappy.mojo](https://github.com/magmalake/snappy.mojo)
for the SNAPPY codec,
[deflate.mojo](https://github.com/magmalake/deflate.mojo) for the DEFLATE half
of GZIP, [zstd.mojo](https://github.com/magmalake/zstd.mojo) for ZSTD and
[lz4.mojo](https://github.com/magmalake/lz4.mojo) for LZ4.
[brotli.mojo](https://github.com/magmalake/brotli.mojo) decompresses in Mojo
and compresses with libbrotlienc, a C library loaded the first time a BROTLI
page is written — see [Codecs](#codecs).

### The Arrow layer lives next door

`ArrayData`, `ArrayArena`, `ArrowType`, `RecordBatch` and both directions of
the C Data Interface are
[arrow-mlake.mojo](https://github.com/magmalake/arrow-mlake.mojo). They used to
live in `src/parquet`; the Arrow layout is not Parquet's, and it stayed here
only because this is where it was first needed. It moved out when `lancedb.mojo`
needed the same code and taking `parquet-mojo` for it would have meant nine tin
dependencies, three of them compression codecs it never calls.

Nothing a consumer writes has to change. `parquet.arrow`, `parquet.carrow` and
`parquet.carrow_import` are re-export shims, and `from parquet import
RecordBatch` and `from parquet.reader import RecordBatch` both still resolve —
they are the same types, not copies. A **source-path** consumer does need to
add `-I ../arrow-mlake.mojo/src`, as above; a consumer taking the tin gets it
as a run dependency.

## API

### `ParquetReader[Codecs: CodecSet = DefaultCodecs]`

| | |
|---|---|
| `ParquetReader.open(path)` | read a file |
| `ParquetReader(bytes)` | read an owned `List[UInt8]` |
| `.num_rows()`, `.num_row_groups()`, `.created_by()` | file metadata |
| `.key_value_metadata()` | `List[Tuple[String, String]]` |
| `.split_offsets()` | Iceberg's `data_file.split_offsets` |
| `.statistics(rg, leaf)` | `TypedStats` — decoded min/max/null count |
| `.offset_index(rg, leaf)`, `.column_index(rg, leaf)` | the page index |
| `.schema` | the `ParquetSchema` (see below) |
| `.select_columns([...])` | project by top-level name |
| `.select_field_ids([...])` | project by Parquet field id |
| `.select_fields([...])` | project by Arrow field index, **sub-fields included** |
| `.select_field_ids_deep([...])` | the same, addressed by Parquet field id |
| `.select_row_groups([...])` | read only these row groups |
| `.prune_row_groups(predicates)` | drop row groups by statistics |
| `.prune_pages(predicates)` | drop *pages* by the `ColumnIndex`; returns the rows left |
| `.page_row_ranges(rg, predicates)` | the row ranges those pages cover |
| `.pages_read()` | data pages decoded since the last `rewind` — what pruning drops |
| `.batch_size` | rows per batch (default 65536) |
| `.max_batch_value_bytes` | `BYTE_ARRAY` bytes per batch per column (default 2 GiB — an Arrow 32-bit offset) |
| `.verify_crc` | check page CRC32s when present (default true) |
| `.num_workers` | threads decoding column chunks, and — in `read_table` — row groups and Arrow assembly (default 1; `0` means one per core) — see [More than one core](#more-than-one-core) |
| `.read_batch()` / `.has_next()` / `.rewind()` | iterate batches |
| `.read_table()` | every selected row group, as a `Table` |

A batch never spans two row groups, and never crosses a gap left by page
pruning, so the last batch of each range can be shorter than `batch_size`. It
is also cut short when its `BYTE_ARRAY` bytes would outgrow an Arrow 32-bit
offset: a column chunk may hold more than 2 GiB of them — the decoded buffer
behind it is 64-bit — but the arrays a batch is made of may not, so the cut is
where the file is absorbed. The cut is the same row for every column, because
the columns of a batch are aligned. `large_string_map.brotli.parquet` in
apache/parquet-testing is the file this is for: two rows whose map keys are a
gibibyte each, which read as two batches of one row.

### `RecordBatch` and `Table`

`RecordBatch` has `num_rows`, `num_columns()`, `name(i)`, `type(i)`,
`column(i) -> ArrayData`, `export_c(i)`, the four typed accessors below, and
`arena` / `roots` for the nested case. `Table` is the list of batches a read
produced, with the same accessors running across all of them:

```mojo
t.column_i64(i)   -> (List[Int64],   List[Bool])   # any integer/date/time/timestamp
t.column_f64(i)   -> (List[Float64], List[Bool])   # float16/32/64
t.column_bool(i)  -> (List[Bool],    List[Bool])
t.column_str(i)   -> (List[String],  List[Bool])   # utf8 or binary
```

Nested values are reached through the arena: a list's `children[0]` is its
element array and its `offsets` say which elements belong to which row; a map's
`children[0]` is the `key_value` struct, whose two children are the keys and
the values.

### Arrow C Data Interface — the output contract

```mojo
var e = batch.export_c(0)            # or export_c(batch.arena, batch.roots[0])
# e.array and e.schema are the addresses of a C ArrowArray and ArrowSchema
var raw = e.into_raw()          # hand ownership to the consumer
```

`export_c` makes two allocations — one for the whole schema tree, one for the
whole array tree — laid out as the C structs, then the pointer arrays, then the
format and name strings and the metadata blocks, then **copies** of every
buffer. The root's `release` callback frees its block and is `abi("C")`, so it
can be called from C, Python or Rust; children carry a release that only marks
themselves released, because a consumer releases the root and the root owns
everything. Because buffers are copied, an export outlives the `RecordBatch` it
came from.

Extension types travel in the schema's `metadata` block as
`ARROW:extension:name`, so a `UUID` column arrives in pyarrow as
`extension<arrow.uuid>` and a `Json` column as `extension<arrow.json>`.

`ExportedArray` releases itself when it goes out of scope unless you call
`into_raw()` first, and `release()` is idempotent.

### Arrow C Data Interface — the input contract

```mojo
var arena = ArrayArena()
var root = import_c(arena, array_addr, schema_addr)   # borrows the pair
var batch = ImportedArray(array_addr, schema_addr).into_batch()  # owns it

var stream = ImportedStream(stream_addr)              # ArrowArrayStream
while True:
    var got = stream.next()
    if not got:
        break
    ...                                               # got.value() is a RecordBatch
```

`import_c` copies, because an `ArrayData` owns its buffers; on a 19-column,
65 536-row NYC-taxi batch — 8.98 MB of Arrow buffers — that is **2.2 ms**
(p50; p90 2.4 ms), about 4 GB/s and 6.6% of what decoding the same batch out
of Parquet costs. A producer's `offset` is honoured by materialising the
window, so a sliced array imports as the rows it names and not the buffer it
sits in.

Ownership follows the interface: `import_c` borrows and releases nothing,
`ImportedArray` owns the pair and releases the two roots exactly once, and
`ImportedStream` owns the stream, its schema and every array `get_next` hands
over — each released as soon as its batch has been copied, so a long scan
holds one batch of producer memory rather than the whole stream.

A format string this library cannot name is an **error carrying the string**,
never a guess: unions, run-end encoding, list views, fixed-size lists, string
views, `date64`, durations, intervals, decimal256 and dictionary-encoded
arrays all raise. `n_buffers` is checked against the format, `n_children`
against the type, and offsets both for monotonicity and against the length of
the child they index into. The interface carries no buffer *sizes*, so a
truncated `utf8` data buffer is undetectable by construction — that limit is
stated rather than papered over.

### `ParquetSchema`

`build_schema(file_metadata.schema)` produces three views:

* `nodes` — the Parquet tree, one `SchemaNode` per `SchemaElement`, each with
  its `max_def`, `max_rep`, `path` and `field_id`;
* `leaves` — the columns that hold data, in column-chunk order, each with its
  physical type, its Arrow type and its levels;
* `fields` / `roots` — the Arrow field tree, where a `LIST` collapses the
  annotated group and its repeated child into one node and a `MAP` keeps the
  `key_value` group as its single `STRUCT` child.

`field_by_name`, `field_by_id` and `leaf_by_path` find things.

### CLI

```console
$ parquet-mojo schema tests/fixtures/nested.parquet
message schema {
  li: list
    element: int32 <- INT32 def=3 rep=1
  lls: list
    element: list
      element: string <- BYTE_ARRAY def=5 rep=2
  m: map
    key_value: struct not null
      key: string not null <- BYTE_ARRAY def=2 rep=1
      value: int64 <- INT64 def=3 rep=1
  …
}

$ parquet-mojo cat tests/fixtures/nested.parquet --json --limit 2
{"li":[1,2,3],"lls":[["a"],["b","c"]],"m":{"k":1},"st":{"a":1,"b":"x"},…}
{"li":[],"lls":[],"m":{},"st":{"a":null,"b":"y"},"lst":[],"lb":[]}

$ parquet-mojo meta tests/fixtures/pageindex.parquet
```

`schema`, `meta` and `cat`, with `--columns a,b`, `--field-ids 1,2`,
`--limit N`, `--json` and `--no-crc`.

## Supported types, encodings and codecs

### Physical and logical types

| Parquet | Arrow | notes |
|---|---|---|
| `BOOLEAN` | `bool` | |
| `INT32` | `int32` | `Int(8\|16\|32, signed)` → `int8`…`uint32` |
| `INT64` | `int64` | `Int(64, false)` → `uint64` |
| `INT96` | `timestamp[ns]` | deprecated; Julian day + nanos, no time zone |
| `FLOAT` / `DOUBLE` | `float` / `double` | |
| `BYTE_ARRAY` | `binary` | `String`/`Enum` → `string`, `Json` → `string` + `arrow.json`, `Bson` → `binary` |
| `FIXED_LEN_BYTE_ARRAY` | `fixed_size_binary[n]` | `Float16` → `halffloat`, `UUID` → `fixed_size_binary[16]` + `arrow.uuid` |
| `Decimal` over `INT32`, `INT64`, `FLBA`, `BYTE_ARRAY` | `decimal128(p, s)` | sign-extended to Arrow's little-endian 16 bytes |
| `Date` | `date32[day]` | |
| `Time(ms)` / `Time(µs\|ns)` | `time32[ms]` / `time64[µs\|ns]` | |
| `Timestamp(ms\|µs\|ns, utc?)` | `timestamp[unit]`, `tz=UTC` when adjusted | |
| `List` | `list` | 3-level, and the 2-level backward-compatibility rules |
| `Map` / `MapKeyValue` | `map` | as `list<struct<key, value>>` |
| group | `struct` | |
| `Variant` group | `struct<metadata: binary, value: binary>` + `arrow.parquet.variant` | shredded groups are unshredded on read; see [Variant](#variant) |
| repeated primitive / repeated group | `list<T>` / `list<struct>` | |

`ConvertedType` is honoured wherever `LogicalType` is absent, which is what
files written before Parquet 2.4 have.

**Not mapped:** `Interval`, `Geometry`, `Geography` and `Unknown`
fall back to their physical type rather than raising, so a file that uses one
still reads. Large (64-bit offset) Arrow types are never produced: Parquet does
not record the distinction, so a pyarrow `large_string` column comes back as
`string` (pyarrow only restores it from its own `ARROW:schema` key/value
metadata, which this reader does not parse — see [Gaps](#gaps)).

### Encodings

| encoding | status |
|---|---|
| `PLAIN` | ✅ all physical types, booleans bit-packed, byte arrays length-prefixed |
| `PLAIN_DICTIONARY`, `RLE_DICTIONARY` | ✅ dictionary page + RLE indices with the bit-width byte |
| `RLE` (booleans) | ✅ with the 4-byte length prefix |
| `RLE` / `BIT_PACKED` (levels) | ✅ v1 length-prefixed, v2 lengths from the header, legacy MSB-first `BIT_PACKED` |
| `DELTA_BINARY_PACKED` | ✅ int32 and int64, blocks and miniblocks, 64-bit wrap-around |
| `DELTA_LENGTH_BYTE_ARRAY` | ✅ |
| `DELTA_BYTE_ARRAY` | ✅ byte arrays and `FIXED_LEN_BYTE_ARRAY` |
| `BYTE_STREAM_SPLIT` | ✅ float, double, int32, int64 and `FLBA` |
| `ALP` | ✅ read (Parquet 2.12) — FLOAT and DOUBLE, bit-identical to the PLAIN reference columns the corpus ships beside them |

### Codecs

`ParquetReader` and `ParquetWriter` are parametrised on a `CodecSet`. The
default, `AllCodecs`, is every codec the Parquet spec defines:

| codec | `AllCodecs` | `PureCodecs` |
|---|---|---|
| `UNCOMPRESSED` | ✅ | ✅ |
| `SNAPPY` | ✅ (snappy.mojo, pure Mojo) | ✅ |
| `GZIP` | ✅ (deflate.mojo, pure Mojo; gzip, zlib and bare DEFLATE framing) | ✅ |
| `ZSTD` | ✅ (zstd.mojo, pure Mojo) | ✅ |
| `BROTLI` | ✅ (brotli.mojo, pure Mojo to read; writes through libbrotlienc) | ❌ |
| `LZ4_RAW` | ✅ (lz4.mojo, pure Mojo) | ❌ |
| `LZ4` (Hadoop-framed, deprecated) | ✅ read only (lz4.mojo, pure Mojo) | ❌ |

libbrotlienc is loaded the first time a BROTLI page is written; reading never
loads a C library. `PureCodecs` is for a program that must not load one at all,
and leaves out LZ4 as well:

```mojo
from parquet import ParquetReader, PureCodecs

var r = ParquetReader[PureCodecs].open("part-0.parquet")
```

A reader on `PureCodecs` that meets one of the others raises a message naming
the codec; every other column of the same file still reads.

## Variant

A group annotated `VARIANT` reads as an Arrow struct of a binary `metadata`
and a binary `value`, carrying the canonical extension name
`arrow.parquet.variant` — over the C Data Interface and IPC too. Readers that
do not know the extension see a plain struct of two binaries. A group with the
annotation but not the Variant shape (say, an extra child) reads as a plain
struct, as it would without the annotation.

**Shredded columns are reassembled.** When the writer moved part of the value
into a `typed_value` subtree, the reader puts it back: every row comes out as
the `metadata`/`value` pair it would have had unshredded, so callers never see
`typed_value`. Partially shredded objects, arrays, nested shredding and every
typed type the spec allows are handled; a file that breaks the shredding rules
(a field both shredded and in `value`, a `typed_value` of a type the spec does
not allow, a non-object `value` beside a shredded object) raises with the
column and the row named. Projecting a Variant column or any leaf in it reads
the whole group.

**No pruning.** The `metadata`/`value` leaves' statistics are bounds on
encoded bytes, not on the values, so `statistics()` reports none for them and
predicates on them never skip a row group or a page. The same holds for every
leaf under `typed_value`: the writer writes their statistics, but the reader
reports only their null counts.

**Writing.** Hand the writer a struct with the extension and exactly a
non-nullable binary `metadata` and a binary `value`, and it writes the
`VARIANT` annotation (specification version 1). Every row is validated on the
way out. `VariantColumnBuilder` builds such a column from encoded pairs or
from JSON text. Columns are written unshredded unless you shred them.

**Shredding on write** is opt-in, per column: describe the shape with
`VariantShredding` (`primitive(type)`, `object(names, fields)`,
`array(element)`, nested as deep as you like) and `shred_variant` returns a
shredded copy of the column, which the writer writes as it is. A value of the
shredded type goes to `typed_value`; anything else stays in `value`, and an
object's unlisted fields stay in `value` as a smaller object, as
`VariantShredding.md` says. The writer checks a shredded struct's shape and
every row against the shredding rules. Shreddable types: `bool`, `int8` to
`int64`, `float32`, `float64`, `decimal128` of precision 1–38 (written as
`INT32` up to precision 9, `INT64` up to 18 and a 16-byte fixed-length array
above, the spec's columns for decimal4, decimal8 and decimal16), `date32`,
`time64[us]`, `timestamp[us|ns]` without a time zone or in UTC, `binary`,
`utf8` and `arrow.uuid`. Reading back gives every value byte for byte, except
that an integer shredded into a wider or narrower integer column (it is
shredded if it fits) comes back in the column's width, a decimal likewise
(it is shredded into a column of the same scale whose precision holds its
digits, and comes back as decimal4, decimal8 or decimal16 by the column's
precision; one of another scale is not rescaled and stays in `value`), and a
string under 64 bytes comes back as a short string — equal values.

```mojo
from parquet.variant_shred import VariantShredding, shred_variant

var shape = VariantShredding.object(
    ["id", "tags"],
    [
        VariantShredding.primitive(ArrowType(AT_INT64)),
        VariantShredding.array(VariantShredding.primitive(ArrowType(AT_UTF8))),
    ],
)
var shredded = shred_variant(arena, col, shape)   # write this column
```

```mojo
from parquet.variant import Variant, variant_from_json
from parquet.variant_arrow import VariantColumnBuilder, variant_bytes_at

var b = VariantColumnBuilder()
b.append_json('{"id": 1, "tags": ["x", "y"]}')
b.append_null()
var col = b^.finish(arena, "v")          # struct + arrow.parquet.variant

var pair = variant_bytes_at(arena, col, 0).value().copy()
var v = Variant(Span(pair[0]), Span(pair[1]))
v.get("tags[1]").value().as_string()     # "y"
v.to_json()                              # {"id":1,"tags":["x","y"]}
```

`parquet.variant` is the binary codec, bounds-checked throughout — malformed
bytes raise, never read past the buffer:

* `VariantMetadata` — the dictionary: version, sorted flag, `key(i)`,
  `find(name)` (binary search when sorted);
* `Variant` — `type_name()`, `is_null`/`is_object`/`is_array`, typed getters
  for every primitive (`as_int`, `as_double`, `decimal_unscaled` +
  `decimal_scale`, `as_date`, `as_timestamp`, `as_uuid`, …), `field(name)`,
  `element(i)`, `get("a.b[2]")`, `validate()` (depth, UTF-8, key order and
  uniqueness) and `to_json()`;
* encoders — `encode_int` picks the smallest width, and decimals, dates,
  times, timestamps (µs or ns, UTC or not), binary and UUIDs have their own
  typed calls; `VariantBuilder` assembles objects against one dictionary, and
  `variant_from_json` turns JSON text into a metadata/value pair.

Verified against implementations this repository did not write:

| what | oracle |
|---|---|
| decoding every primitive, string, object and array case, and the encoders writing those exact bytes | Apache parquet-testing `variant/` (`data_dictionary.json` and the binary files) |
| unshredding: 129 valid cases byte-for-byte, 6 the spec says must fail raise, 2 marked invalid refused | Apache parquet-testing `shredded_variant/` (Iceberg's shredding cases) |
| reading DuckDB's shredded and unshredded files: 72 values each | DuckDB 2.0.1 — its own `variant_typeof` and JSON, captured in `duckdb.expected.json` |
| what we write: the annotation, and DuckDB reading the same values back | pyarrow 25 (schema shows `Variant(1)`, bytes unchanged), DuckDB 2.0.1 (`pixi run verify-written`) |
| what we shred: DuckDB reads every shredded column (objects with nested fields and arrays; one column per shreddable type; decimal4, decimal8 and decimal16 values in decimal columns of precision 5, 9, 18 and 38) as it reads the same rows unshredded, and the `typed_value` columns hold what the spec puts there | DuckDB 2.0.1 (`variant_typeof` and JSON per row), pyarrow 25 (the physical columns) — `pixi run verify-written` |

pyarrow 25 has no Variant type, so it is the oracle for the annotation, the
bytes and the physical shredded columns only, never for the values.

## For Iceberg

`iceberg.mojo` reaches everything it needs through the package root:

```mojo
from parquet import (
    ParquetReader, AllCodecs, CodecSet,         # the reader
    Table, RecordBatch, ArrayData, ArrowType,   # what it returns
    export_c, ExportedArray,                    # Arrow C Data Interface, out
    import_c, import_batch_c, ImportedArray,    # …and in
    ImportedStream,                             # ArrowArrayStream
    ParquetSchema, build_schema, LeafColumn,    # schema and field ids
    TypedStats, ScalarValue, decode_stats,      # lower/upper bounds
    Predicate, OP_EQ, OP_LT, OP_LE, OP_GT, OP_GE, OP_NE,
)
from parquet.bloom import BloomFilter, read_bloom_filter
```

The four things Iceberg specifically wants:

* **field-id projection** — `reader.select_field_ids([1, 3, 7])` resolves
  `SchemaElement.field_id` anywhere in the tree, including nested elements.
  `select_field_ids_deep` goes one step further and projects *into* a nested
  column: give it the id of a struct field and the batch comes back as that
  struct with only that field in it, having decoded only the leaves under it.
  Ancestors are kept as wrappers, a map always keeps its key, and the roots
  come out in the order they were asked for;
* **`split_offsets`** — `reader.split_offsets()` is each row group's
  `file_offset`, falling back to its first column chunk's starting page, which
  is what `data_file.split_offsets` records;
* **bounds** — `reader.statistics(rg, leaf)` returns `TypedStats` with `min` and
  `max` already decoded to `Int64` / `UInt64` / `Float64` / bytes against the
  column's physical *and* logical type, plus `null_count` and
  `distinct_count`. The deprecated `min`/`max` fields are only trusted for
  types whose old sort order was correct;
* **bloom filters** — `read_bloom_filter(file_bytes, column_metadata)` returns
  a split-block filter with `might_contain_string` / `_i64` / `_f64` /
  `might_contain(ScalarValue)`, hashing exactly as the spec's PLAIN-encoding
  XXH64 does. `reader.bloom_filter(rg, leaf)` is the same by row group and
  leaf;
* **dictionaries** — `reader.dictionary_values(rg, leaf)` returns every
  distinct value of a chunk, or `None` unless it is certain that all of the
  chunk's data pages are dictionary-encoded: by `encoding_stats`, by format
  1.0's encoding names, or because this library wrote the file.

`bloom_filter_range` and `dictionary_range` say which bytes those two need, for
a caller that fetches ranges. A filter whose footer entry has no length (it is
newer than the filters) gets an upper bound from what follows it in the file.
`reader.fetch_bloom_filters = False` leaves the filters out of
`needed_byte_ranges`, for a caller that probes them first or not at all.

Row-group pruning is `reader.prune_row_groups([Predicate("k", OP_GE, ...)])`,
which returns how many row groups survived.

Page pruning is `reader.prune_pages([...])`, which returns how many rows
survived — and then actually skips the pages outside them: a page the index
puts outside every wanted row range has its header parsed, so the next page can
be found, and is never decompressed or decoded. `reader.pages_read()` is the
count of pages that *were*, which is the only way to tell a read that skipped
pages from one that did not, since both give the same rows. On the test suite's
800-row `list<int64>` fixture a two-row predicate takes it from 400 pages to
three; on `manypages.parquet`, from 120 to three.

**Repeated columns are pruned too.** `OffsetIndex.first_row_index` is the
number of records complete before a page begins, so page `k` holds values for
rows `[first_row_index[k], first_row_index[k + 1]]` — closed at the top,
because a record can still be in flight when a page ends. A matching page
therefore keeps one row more than it completes, and a page range is rounded
outward the same way; a chunk whose first slot turns out to continue a record
is decoded whole rather than from a seam that cannot be trusted.

## Tests

`pixi run test` runs the suite on the pinned Mojo release (1.3.0),
Linux and macOS. `pixi run -e codecs test-codecs` adds tests for ZSTD,
BROTLI and LZ4, including a write/read round trip through each and the
ZSTD-compressed Iceberg fixtures.

**pyarrow is the oracle.** `tools/gen_fixtures.py` writes 24 fixtures with
pyarrow 25.0.1 and `tools/oracle_pyarrow.py` reads each one back and dumps
**every value of every column** to a JSON file beside it — nulls as `null`,
floats as their exact IEEE-754 bits, decimals as their unscaled 128-bit
integer, binary as hex, timestamps as the integer they store, lists as arrays,
structs as objects, maps as arrays of pairs. The Mojo suite reproduces each
oracle from its own decode, value by value *and* as a CRC32 over a canonical
serialisation of the whole column — **over 20,000 value assertions across 23
fixtures**, and again at batch sizes 1, 3, 64 and 997 to prove batching does
not change anything.

Beyond value parity the suite covers:

- the Arrow type each logical type maps to, integer widths and signs, the
  extension types, `INT96`, and the level and shape of every nested fixture;
- the **two-level list** backward-compatibility rules, built from synthetic
  `SchemaElement`s (pyarrow 25 no longer writes 2-level lists, even with
  `use_compliant_nested_type=False` — it writes a 3-level list whose inner
  field is named `item`, which `legacy_list.parquet` does cover);
- **nine real Iceberg data files** from the sibling tins' test warehouses, six
  of them written by `parquet-rs 58` rather than pyarrow — a second writer, a
  root schema element named `arrow_schema`, top-level `required` columns
  (which pyarrow never writes), Iceberg field ids on every column, and a
  position-delete file using the reserved ids 2147483546 and 2147483545;
- projection by name and by field id, row-group selection, and pruning by
  integer, string and float statistics — including that a file *without*
  statistics prunes nothing;
- **page-level pruning** against `manypages.parquet` (20 pages per row group,
  disjoint ranges): a `k in [1200, 1210)` predicate must keep every matching
  row and drop most of the rest, a string predicate must do the same, an
  impossible predicate must leave nothing, a file with no page index must be
  left alone, pruning must compose with batching — and the same again against
  a page index **our own writer** produced;
* **pages really skipped**, which correct values cannot show, since not
  skipping is correct too: `pages_read()` over an 800-row `list<int64>`
  fixture in four row groups at two records a page must fall from 400 to
  three for a predicate matching two rows, and stay there with the row-group
  axis running and at a batch size of two — with every row that comes back
  equal, value for value, to the same row of a full read. The seam cases are
  pinned on their own, on a chunk hand-built to break its pages *inside* a
  record, which no writer here or in pyarrow produces: a window that opens on
  such a seam decodes the whole chunk instead, and one that ends on it keeps
  only whole rows;
- **batches cut by their value bytes**, with `max_batch_value_bytes` lowered so
  the machinery `large_string_map.brotli.parquet` needs is testable without a
  two-gibibyte fixture: 40 rows of `list<string>` at 128 value bytes a row must
  come back in ten batches of four at a 512-byte cap, unchanged and in order at
  caps that do not divide evenly and at one row a batch, the same with the
  row-group axis running — and a cap below a single row must raise with the
  column named, because no batch boundary splits one row;
- statistics decoded to typed min/max compared against pyarrow's, per column
  chunk of five fixtures;
- `split_offsets`, `created_by` and key/value metadata against the oracle;
- the `OffsetIndex` and `ColumnIndex` of every chunk of `pageindex.parquet`,
  and that `nostats.parquet` has neither;
- bloom filters: all 200 keys of each of three columns must be reported
  present, and at least 400 of 500 absent keys must be ruled out; the same for
  nine types in files written by pyarrow and by DuckDB; and every fixture
  written with a filter on every column, where no value of any chunk may be
  missing from its filter;
- dictionaries: `dictionary_values` must hold every value of the chunk for each
  chunk it answers for, in pyarrow's files and in ours;
- the C Data Interface, outbound: format strings, flags, buffer counts,
  offsets and values for flat, nested and extension columns, and that
  `release` is idempotent;
- the C Data Interface, inbound: every column of every fixture exported and
  imported back and compared on both values *and* arena layout, a producer's
  `offset` honoured at three unaligned starts, a wrong `n_buffers`, a child
  shorter than the list that indexes it, and a released pair. The Arrow layer's
  own unit tests — format strings, `ArrowArrayStream`, arrays built by hand
  rather than read out of a fixture — are
  [arrow-mlake.mojo](https://github.com/magmalake/arrow-mlake.mojo)'s, along
  with the pyarrow-as-producer gate;
- unit tests for bit widths, ULEB128, zigzag, hybrid RLE runs, legacy
  `BIT_PACKED`, PLAIN, dictionary gather, `BYTE_STREAM_SPLIT` and
  `DELTA_BINARY_PACKED` headers;
- the writer: every fixture through write → read → the original oracle, at
  four different option sets, and the schema shape, field ids, statistics,
  split offsets, page index and key/value metadata of what it wrote;
- **Variant**: see [Variant](#variant) for the oracles, plus truncated
  metadata, offsets out of range, a field id past the dictionary, an unknown
  primitive type id and nesting past the 512-level limit — each must raise;
- **hostile input**: an empty file, a 7-byte file, bad leading and trailing
  magic, every one of 23 truncations of a real file, a flipped byte inside a
  checksummed page, eleven single-byte corruptions of a page header, a
  dictionary index out of range, and a level above the column maximum — each
  must raise, and none may crash or read out of bounds.

### The C Data Interface, verified against pyarrow

`pixi run verify-c` builds `tools/carrow_export.mojo` into a shared library
with one C entry point, and `tools/consume_c_data.py` dlopens it, hands the two
structs straight to `pyarrow.Array._import_from_c`, and asserts the imported
array equals what pyarrow itself reads from the same file — then drops it, so
pyarrow calls our `release` callback.

**58 columns across 11 fixtures** — flat primitives, decimals over all three
physical layouts, `INT96` timestamps, `UUID` and `Json` extension types,
`halffloat`, lists, lists of lists, maps, structs, lists of structs, an
all-null file, a legacy list file and Variant columns — import into pyarrow and compare equal.

### The C Data Interface inbound, verified against pyarrow

That gate moved with the code it gates:
`pixi run verify-c-import` is
[arrow-mlake.mojo](https://github.com/magmalake/arrow-mlake.mojo)'s now. It has
**pyarrow** build the arrays and `_export_to_c` hand them over, so the producer
is one we did not write, and checks 63 cases twice each — once on the type the
format string parsed into, and once by re-exporting and asking pyarrow whether
it got back what it sent.

### Fixtures

`tests/fixtures/PROVENANCE.md` lists all 24 with their size, row count and what
each covers, and `tests/fixtures/iceberg/PROVENANCE.md` says where each of the
nine Iceberg data files came from and what it is worth testing against. The
whole directory including the oracles is under 4 MB. Regenerate the pyarrow
half with `pixi run fixtures` and the DuckDB Variant files with
`pixi run variant-fixtures` (both need `uv`); the Iceberg files and Apache
parquet-testing's Variant files (`parquet-testing/PROVENANCE.md`) are copied
verbatim and are not regenerated.

## Performance

**For what this costs inside a real query, see
[taxibench.example](https://github.com/magmalake/taxibench.example)**: eight
analytical queries over 79,478,796 NYC taxi trips, read through
[iceberg-mojo](https://github.com/magmalake/iceberg.mojo) and through
PyIceberg, with every answer diffed between the two before a timing is quoted.
Profiling that suite is where `open_projected` and `needed_byte_ranges` came
from — it showed a scan reading a whole 60 MiB file to decode four columns of
nineteen, and that reading the other 47 MiB cost more than decompressing the
13 it wanted.

It is also where the decoder was measured against pyarrow like for like, on
the same columns with neither side's filter reducible: **the decode itself is
already about 8.5% cheaper per column.** The gap that mattered was never
decode speed; it was bytes fetched.

The rest of this section is the in-repo microbenchmark, which measures this
library against one fixture rather than a whole query.
To measure a change of your own before and after, see
[CONTRIBUTING.md](CONTRIBUTING.md#measuring-performance).

`pixi run -e bench bench` against `pixi run bench-pyarrow`, single threaded,
Apple M4, CRC verification off on both sides. Both timers cover the same
thing — bytes in memory to Arrow arrays, and Arrow arrays to bytes — and
neither side times a copy of the input file: reads go through
`ParquetReader.from_span`, so the bytes are allocated once and every
iteration reads the same buffer, exactly as pyarrow gets a `pa.py_buffer`
over the same bytes. Mean of three timed repetitions through
[bench.mojo](https://github.com/magmalake/bench.mojo), not a best-of-N.

Both columns below were re-measured in the same session, so they compare.

Every push to `main` re-runs these on a GitHub runner and appends to a history
published at
[magmalake.github.io/parquet.mojo/benchmarks](https://magmalake.github.io/parquet.mojo/benchmarks/).
Those numbers are slower and noisier than the tables below, which were taken on
an M4 — each history is keyed by machine, so the two stay separate series and
are never averaged together. The two 1M-row rows are absent there: they need
`build/bench-wide.parquet`, which is generated rather than committed, so CI
skips them. The pyarrow comparison is a local check too.

### Reading

| file | parquet.mojo | pyarrow 25.0.1 | ratio |
|---|---|---|---|
| 1M rows × (int64, double, dictionary int64, dictionary string), 18 MiB | **4.75 ms** — 211 M rows/s, 3.9 GB/s | 9.00 ms — 111 M rows/s, 2.1 GB/s | **parquet.mojo 1.9×** |
| 100k rows × 5 mixed types incl. a list column, ~1% nulls, snappy, 1.3 MiB | 4.58 ms — 21.9 M rows/s, 307 MB/s | 4.30 ms — 23.3 M rows/s, 328 MB/s | pyarrow 1.07× |
| 1,000 rows × 3 columns, 20 KiB | **0.147 ms** — 6.8 M rows/s | 0.53 ms — 1.9 M rows/s | **parquet.mojo 3.6×** |
| 400 rows × 12 columns, every encoding, 19 KiB | **0.115 ms** — 3.5 M rows/s | 0.22 ms — 1.8 M rows/s | **parquet.mojo 1.9×** |
| 500 rows, v2 pages, 13 KiB | **0.086 ms** — 5.8 M rows/s | 0.21 ms — 2.4 M rows/s | **parquet.mojo 2.4×** |

### Writing

| file | parquet.mojo | pyarrow 25.0.1 | ratio |
|---|---|---|---|
| 1M rows × (int64, double, dictionary int64, dictionary string) | 46.6 ms — 21.5 M rows/s, 400 MB/s | 31.6 ms — 31.7 M rows/s, 604 MB/s | pyarrow 1.5× |
| 100k rows × 5 mixed types incl. a list column | 14.8 ms — 6.8 M rows/s, 155 MB/s | 8.57 ms — 11.7 M rows/s, 279 MB/s | pyarrow 1.7× |

Every number in both tables is one core on both sides, which is what makes
them comparable: the reads leave `ParquetReader.num_workers` at its default of
1, and pyarrow is pinned with `set_cpu_count(1)`, `set_io_thread_count(1)` and
`use_threads=False`. The writes leave `WriterOptions.num_workers` at 1 too;
`bench_write_big_w4` / `bench_write_wide_w4` are the same writes on four
threads.

A read *can* now use more than one core — see [More than one
core](#more-than-one-core) — and `tools/bench_pyarrow.py` grew a second leg
that lets pyarrow have all of them, so the threaded-against-threaded
comparison can be measured rather than guessed at. Neither is folded into the
tables above: a table that mixed worker counts would not compare anything.

**One row moved a long way and it is worth saying so.** The 100k-row read
was previously published as parquet.mojo 4.3 ms against pyarrow **2.3 ms**,
a 1.9× win for pyarrow. Re-measuring today with the same pyarrow 25.0.1 on
the same fixture puts pyarrow at 4.30 ms — near parity rather than a
comfortable lead. The parquet.mojo side barely moved (4.3 → 4.58 ms, and
that much is mean-versus-best-of-N), and every other pyarrow row moved less
than 10%, so this is not the machine being warm. The 2.3 ms figure does not
reproduce here; the table above is what this machine measures today.

The small-file rows also widened in parquet.mojo's favour, for the mirror
image of the same reason: pyarrow's per-call overhead is a larger share of a
0.2 ms read than of a 9 ms one, and a mean over thousands of calibrated
iterations captures it more faithfully than a best-of-N did.

### Where the time goes

`pixi run profile` splits a read into stages and prints the table, so an
optimisation can be aimed rather than guessed at. For the 1M-row file, in
milliseconds:

| stage | before | now |
|---|---|---|
| footer + page headers | 0.7 | 0.3 |
| decompression | 0.8 | 0.4 |
| definition / repetition levels | 32.3 | 0.03 |
| value decoding | 27.8 | 1.2 |
| dictionary gather | 9.1 | 3.0 |
| per-page concatenation | 2.5 | — |
| row index | — | 0.0 |
| Dremel assembly | 18.1 | 1.0 |
| **total** | **76.0** | **4.3** |

What changed, in order of what the profile said to fix:

* **Levels.** A page whose definition levels are all the column maximum — any
  column with no nulls — is recognised from its run headers and never
  materialised at all; `ColumnData.all_present` stands in for the array. Pages
  that do have nulls decode whole runs at a time, a repeated run as a fill and
  a bit-packed run as one unaligned 64-bit load, shift and mask per value.
* **The row index.** A column with one slot per row was building a
  row-to-slot array holding `k` at `k`, and a column with no nulls a
  row-to-value array holding the same thing. Neither is built now.
* **Values.** Dictionary indices decode straight into a `UInt32` buffer with
  no `UInt64` detour; PLAIN values and the dictionary gather write onto the
  end of the chunk's own buffer, so a page's bytes are copied once instead of
  twice; byte arrays move eight bytes at a time into a buffer with slack.
* **Assembly.** When every slot of a range becomes a row — any top-level
  column, null or not — the array is built one buffer at a time: the validity
  bitmap in one pass over the levels, the values in one pass that copies the
  present ones into place. The value-by-value path is left for decimals,
  `INT96` timestamps and narrow integers carried in a wider physical type,
  where the Arrow bytes are not the Parquet bytes.
* **Snappy.** snappy.mojo 0.1.1 moves literals and non-overlapping copies 16
  bytes at a time; the compressed benchmark file spent a third of its read in
  that loop.

The writer got the same treatment: `shred_flat` moves a whole unnested column
in one pass instead of a recursive call per row, the dictionary builder is an
open-addressed table keyed on the integer value rather than a
`Dict[UInt64, List[Int]]`, and the chunk's statistics are folded from its
pages instead of scanning every value a second time. 584 ms to 41.6 ms.

What is left, if you want to take it further: the remaining gap on the
nullable/nested file is Dremel assembly of the list column and the per-page
allocation of the decompression buffer, and the biggest single item on the
wide file is the dictionary gather. A `keep_dictionary` option that handed
back an Arrow dictionary array would remove the gather entirely for consumers
that can take one.

### More than one core

```mojo
var r = ParquetReader.open("part-0.parquet")
r.num_workers = 4        # 1 = sequential (the default); 0 = one per core
var t = r.read_table()
```

**A decode task is a *(row group, column chunk)* pair.** Reading a row group is
`read_column_chunk` per projected leaf, then one pass over that chunk's levels
to build the per-row index — and by the table above that is about 85% of a
read. Chunks are independent through decode, so the tasks share nothing but
the immutable file bytes: each writes only its own four output slots, and a
task that fails writes a string into its own error slot, which the caller
re-raises in group-then-leaf order after the join. The same corrupt file
therefore gives the same error at any worker count, and
`test_num_workers_is_bit_identical` asserts byte-for-byte equal Arrow buffers,
null counts and offsets across the whole fixture corpus.

**Three axes, one budget.** Columns alone are bounded by the *slowest chunk*:
the wide file's fourth column is a dictionary string column that is most of
the decode on its own, so once it has a thread there is nothing left to
overlap and three columns idle. Row groups are the axis with width exactly
there, and `read_table` uses it — it flattens every *(row group, leaf)* pair
of a window of row groups into **one** work list for **one** pool, so
`num_workers = 4` is four threads and not four row groups times however many
columns. Nesting a pool per row group would oversubscribe; flattening cannot.
It also keeps a one-row-group file — most of this corpus, and every Iceberg
data file here — as parallel as it was: splitting the budget by row group
instead measures 1.7× *slower* on that case, because there is only one row
group to split.

The third axis is **Arrow assembly**: turning decoded values and levels into
Arrow buffers, one array per Arrow field. It used to run on the calling thread
after the join, and once decoding was spread it was the entire serial
remainder — `pixi run profile` put it at 32% of the mixed read and 16% of the
wide one, and Amdahl's law on those two numbers predicted the observed scaling
to within a few percent. `read_table` now fans it out as well, one task per
*(batch, top-level field)* pair over the whole window, drawing from the same
budget as everything else.

**The arena does not move.** An Arrow array names its children by index into
its batch's arena, so building the top-level fields on several threads and
appending them as they finished would shift every index: identical values,
different structure, which is the kind of wrong a value-comparing test cannot
see. Each task therefore builds into its own arena starting at index 0, and
the calling thread grafts those into the batch in field order, shifting each
child index by the graft point — so the batch that comes out is the sequential
one node for node, not merely one holding the same values.
`tests/fingerprint.mojo` folds arena layout as well as buffers so that a break
in that order fails `test_num_workers_is_bit_identical`, and
`test_the_fingerprint_catches_a_permuted_arena` is the control that says the
fold can see a permutation at all.

**The streaming path is unchanged.** `read_batch` holds exactly one row
group's decode state at every worker count, because that is the contract an
iterator makes, and it still assembles on the calling thread — a fan-out per
batch would pay for a pool to do one batch's worth of work. `read_table` was
always going to materialise every row group, so it is allowed the second axis
— bounded at `num_workers` row groups of intermediate state, never growing
with the size of the file — and the third costs no memory at all, because an
assembly task builds the arrays the batch was going to hold anyway.
`num_workers = 1`, the default, is a separate branch throughout: no context is
built, no thread is started, and `_load` calls the same `_decode_leaf` the
tasks do, straight through.

Measured on the M4 (4 performance cores, 6 efficiency), p50 of three timed
repetitions (p90 in brackets), CRC verification off, against pyarrow 25.0.1
given the same file — once pinned to one thread and once with
`use_threads=True` and its default CPU count:

| workers | 1M × 4 cols, 18 MiB | 100k × 5 cols incl. a list, snappy |
|---|---|---|
| 1 | 4.96 ms (5.02) | 3.28 ms (3.30) |
| 2 | 3.41 ms (3.47) | 2.02 ms (2.05) |
| 4 | 2.36 ms (2.43) | 1.15 ms (1.17) |
| 8 | 2.17 ms (3.03) | 0.95 ms (1.25) |
| 10 | **2.13 ms** (3.03) | **0.94 ms** (2.03) |
| pyarrow, 1 thread | 7.82 ms (8.17) | 2.31 ms (2.44) |
| pyarrow, 10 threads | 2.70 ms (2.83) | 0.72 ms (0.83) |

**Where it bends now.** 2.33× on the wide file and 3.50× on the mixed one, and
neither ladder turns over any more: before assembly was spread, both were
*slower* at ten workers than at eight. Fitting Amdahl's law to the eight-worker
point puts the effective serial fraction of the mixed read at 19%, down from
43%, and the wide one at 36%, down from 41%. Most of what is left is not serial
work — the footer parse and two pool spawn/joins are together under 0.15 ms —
but parallel inefficiency: eight threads on four performance cores and six
efficiency cores are not eight cores' worth of anything.

The wide file gains least from this, and the reason is in the profile: its
assembly is almost all bulk buffer copying, which is bandwidth-bound, so
spreading it across cores returns much less than the core count. The mixed
file's assembly is Dremel work over levels — per-slot branches, not memcpy —
and that scales.

**Against threaded pyarrow.** On the wide file this is **1.27× faster** than
pyarrow with all ten of its threads (2.13 ms against 2.70 ms), up from 1.13×.
On the mixed file pyarrow is still ahead, but by **1.3×** (0.72 ms against
0.94 ms) rather than the 2.3× it was — and the sequential assembly pass is no
longer the answer for the rest. pyarrow keeps a tighter p90 on both.

## Gaps

* **A single row holding more than 2 GiB of `BYTE_ARRAY` data** — a *chunk*
  that large now reads: `PhysBuffer` addresses its bytes with 64-bit offsets,
  and the batch is cut short so each Arrow array stays inside the 32-bit offset
  its `binary`/`string` layout has (see `max_batch_value_bytes`). One row that
  large has no batch boundary that would help, and raises with the column
  named. Reading *that* needs Arrow's `large_binary`, which this does not have.
* **Encryption** — a `PARE` footer or an encrypted column raises. Parquet
  modular encryption is not implemented.
* **`ARROW:schema` metadata** — pyarrow stores an Arrow IPC schema in the
  file's key/value metadata and uses it to restore types Parquet cannot record
  (`large_string`, `fixed_size_list`, dictionary-encoded columns as Arrow
  dictionaries). Reading it would need a Flatbuffers parser; this reader
  derives everything from the Parquet schema alone, like `parquet-mr` does. The
  values are identical, only the Arrow type differs.
* **`marrow`** — kszucs/marrow is the Arrow-in-Mojo library this would
  otherwise build on, but it pins `mojo == 0.26.3.0.dev2026032105`, far older
  than the Mojo this tin builds with, so it does not compile here. The
  Arrow buffers here are in-repo (`parquet.arrow`) and the C Data Interface is
  the interoperability boundary instead.
* **Writer** — see below.

## Writer

`ParquetWriter` takes exactly what the reader produces — an `ArrayArena` and
the indices of the top-level arrays in it — so a round trip is four lines:

```mojo
from parquet import ParquetReader, ParquetWriter, WriterOptions

var r = ParquetReader.open("in.parquet")
var t = r.read_table()

var opts = WriterOptions()
opts.codec = CompressionCodec.ZSTD.value
opts.row_group_size = 100_000
var w = ParquetWriter(opts^)
w.add_metadata("iceberg.schema", schema_json)
for b in t.batches:
    w.write_batch(b.arena, b.roots)
var bytes = w^.finish()
```

`WriterOptions` carries `codec`, `row_group_size`, `data_page_size`,
`use_dictionary`, `write_statistics`, `write_page_index`, `created_by`,
`bloom_filters` and `num_workers`.

**Bloom filters.** Name the leaf columns that get one, by dotted path:

```mojo
opts.bloom_filters = [
    BloomFilterOptions("id"),
    BloomFilterOptions("user.email", fpp=0.001, max_bytes=4 << 20),
]
```

Each chunk of the column gets a split-block filter sized for its distinct
values at `fpp` (default 0.01), or for `ndv` values if you set it, up to
`max_bytes` (default 1 MiB): about 1.2 bytes a distinct value, rounded up to a
power of two because parquet-cpp reads no other size. They are written between
the last row group and the page indexes, so the writer holds them until
`finish`. `BOOLEAN` columns cannot have one. None are written by default.

**Streaming.** The writer does not have to hold the file. `write_batch_to`
hands each row group to a `ByteSink` as soon as it is encoded, and
`finish_to` writes the page indexes and footer and returns a `WrittenFile`:
the `FileMetaData` it wrote — every chunk's sizes, value counts, statistics
and offsets — and the file size, so nothing has to be read back out of the
bytes. `ListSink` collects in memory, `FileSink` writes a local file, and
anything with `write_bytes(Span)` will do. `finish()` is `finish_to` into a
`ListSink`.

```mojo
var sink = FileSink("out.parquet")
for b in t.batches:
    w.write_batch_to(b.arena, b.roots, sink)
var written = w^.finish_to(sink)   # written.metadata, written.file_size
sink.close()
```

**More than one core.** `num_workers` encodes a row group's pages on that
many threads (`0` = one per core; `1`, the default, the calling thread). It
is one budget, as on the reader: a per-column plan — the dictionary and the
page breaks — and then every page of every column, each one `parallel_for`,
never one inside another. Each page is a pure function of its column and its
plan and the pages are laid out in file order afterwards, so the file is
byte-identical at any setting; `test_parallel_write_is_byte_identical`
checks every fixture at 2, 4 and every-core workers under four option sets.
Because the unit is the page, a single wide column spreads too: a GH Archive
batch of 50,000 rows whose JSON column is 180 MB encodes in 81 ms on four
threads against 200 ms on one (ZSTD, M4).

What it writes:

| | |
|---|---|
| metadata | Parquet 2.6 `FileMetaData`, `created_by`, key/value metadata |
| pages | v1 data pages, split at record boundaries by `data_page_size` — a `PLAIN` byte-array page by the bytes it holds, other pages at their type's width a value; a dictionary page when the dictionary pays for itself |
| values | `PLAIN` and `RLE_DICTIONARY` (the dictionary is dropped for a column where it would be bigger than the data) |
| levels | `RLE`, with the 4-byte length prefix a v1 page wants |
| types | every type the reader maps, written back to the physical type it came from; decimals as `FIXED_LEN_BYTE_ARRAY(16)`, which is legal at any precision Arrow can hold, or with `WriterOptions.store_decimal_as_integer` as `INT32` up to precision 9 and `INT64` up to 18 (a shredded Variant's decimals always are) |
| nesting | three-level lists, `key_value` maps, structs — the compliant layouts |
| **field ids** | on every schema element that has one, which is what Iceberg needs |
| statistics | `min_value` / `max_value` / `null_count` per chunk, in the sort order each logical type requires (unsigned integers unsigned, decimals by sign then magnitude, NaNs excluded) |
| bloom filters | split-block, XXH64, uncompressed, with offset and length in the footer, for the columns in `WriterOptions.bloom_filters` |
| page index | an `OffsetIndex` and a `ColumnIndex` per chunk, with per-page bounds and null counts |

Not written: v2 data pages, the delta and byte-stream-split encodings, page
CRC32s, `INT96`, `encoding_stats`, and encryption.

**pyarrow reads what we write.** `pixi run verify-written` writes all 22
fixtures back out through our writer — plus three of them again with the
dictionary off, uncompressed, and with GZIP at a 4-row row group and a 32-byte
page, and six with bloom filters, with the dictionary and without — then has
pyarrow read every one and compare it with the original.
**43 files, 291 columns, all equal.** In the Mojo suite, `test_write_round_trip` sends every fixture through write → read and checks the
result against the *original* pyarrow oracle, value by value.

It also checks the bloom filters (`tools/verify_bloom.py`): DuckDB probes ours
for 2,798 values they hold and 2,400 they do not, and for 88 columns our bit
set must equal the one pyarrow writes for the same values. pyarrow cannot read
a filter from Python, so that is a comparison of two writers.

## Tasks

| task | what it does |
|---|---|
| `pixi run test` | the test suite |
| `pixi run check` | the tests plus a build of the CLI |
| `pixi run -e codecs test-codecs` | the ZSTD / LZ4 tests |
| `pixi run bench` | the decode and encode benchmarks |
| `pixi run profile` | per-stage decode profile: where a read spends its time |
| `pixi run bench-pyarrow` | pyarrow's numbers for the same files, one thread and threaded (needs `uv`) |
| `pixi run stress` | the threaded read path under load, with a watchdog |
| `pixi run stress-tsan` | the same under ThreadSanitizer (macOS; see `tests/run_stress.sh`) |
| `pixi run stress-tsan-control` | what a ThreadSanitizer finding here means (see `tests/tsan_control.mojo`) |
| `pixi run cli schema f.parquet` | build and run the CLI |
| `pixi run verify-c` | import the C Data Interface export into pyarrow |
| `pixi run verify-c-import` | have pyarrow produce arrays and a stream, and import them |
| `pixi run verify-written` | write every fixture back out and have pyarrow read it, and DuckDB the Variant ones |
| `pixi run fixtures` | regenerate the fixtures and their oracles |
| `pixi run variant-fixtures` | regenerate the DuckDB Variant fixtures |
| `pixi run bloom-fixtures` | regenerate the pyarrow and DuckDB bloom filter fixtures |

## License

Apache-2.0. Fixtures are generated by pyarrow and DuckDB and carry no
third-party code, except `tests/fixtures/parquet-testing/`, copied from Apache
parquet-testing under the same licence.
