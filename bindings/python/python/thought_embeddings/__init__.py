"""zte: thought embeddings from EEG, built natively in Rust.

The heavy lifting lives in the Rust crates; this package exposes them by area, so the Python API and the `zte-rs`
command line never diverge:

- `zte.store`: the content-addressed store (`Store`, `StoreError`, `StoreStatus`), also importable from `zte`.
- `zte.ingest`: the ZuCo corpus parsed into the store once, read back as NumPy arrays without copying.

`init_logging` forwards the Rust crates' events to the Python logger `zte`; `crates` lists where every crate stands.

Example:
    >>> import tempfile
    >>> import zte
    >>> store = zte.Store(tempfile.mkdtemp())
    >>> store.put_bytes('demo.note', 'note.txt', b'hello')[1]
    'created'
"""

from . import ingest, store
from .store import Store, StoreError, StoreStatus
from .zte import CrateStatus, __version__, crates, init_logging

__all__ = [
    'CrateStatus',
    'Store',
    'StoreError',
    'StoreStatus',
    '__version__',
    'crates',
    'ingest',
    'init_logging',
    'store',
]
