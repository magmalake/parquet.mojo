"""Deprecated: `AllCodecs` now lives in `parquet` and is its default.

```mojo
from parquet import ParquetReader    # reads every codec
```

This package only re-exports the name, so that existing imports keep working.
"""

from parquet.codec import AllCodecs  # noqa: unused-import
