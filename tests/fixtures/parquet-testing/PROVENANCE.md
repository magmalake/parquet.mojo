# Apache parquet-testing Variant files — provenance

Copied unmodified from [apache/parquet-testing](https://github.com/apache/parquet-testing)
at commit `c2530e407a50ccd9ccefa7292d45c88582c48865` (2026-12-02), under the
Apache License 2.0 (the same licence as this repository; see `LICENSE`).
Each directory's own `README.md` comes with it and says how the files were
made. Only the two directories below were taken, and from `variant/` the
Spark script `regen.py` was left out — nothing here runs it.

| directory | what it holds | what it is the oracle for |
|---|---|---|
| `variant/` | one `.metadata`/`.value` pair per case — every primitive type id, short and long strings, objects with 1- and 2-byte field ids and offsets and a 4-byte element count, arrays, nesting — and `data_dictionary.json` with the value each one holds | the binary decoder (`Variant`, `to_json`) and the typed encoders, which must write exactly these bytes |
| `shredded_variant/` | 137 Parquet files with a shredded `var` column (Iceberg's test cases: primitives, objects partially shredded, arrays, nested), each valid row's unshredded `metadata ++ value` in a `.variant.bin`, and `cases.json` tying them together, including six files a reader must refuse | unshredding on read, which must give exactly the expected bytes |

`tests/variant_check.mojo` reads them; `data_dictionary.json` has a trailing
comma that strict JSON parsers reject, which the test drops before parsing.

To refresh: check out the commit wanted, copy the two directories over these,
delete `variant/regen.py`, update the commit above, and run `pixi run test`.
