"""thought_embeddings: thought embeddings from brain recordings, built natively in Rust.

The heavy lifting lives in the Rust crates; this package exposes them by area, so the Python API and the `the` command
line never diverge:

- `thought_embeddings.store`: the content-addressed store (`Store`, `StoreError`, `StoreStatus`), also importable
  from `thought_embeddings`.
- `thought_embeddings.ingest`: the engine, for any dataset: fetch its files, build it into the store once (native
  parse, lowering to THE-IR), verify its parse.
- `thought_embeddings.ir`: THE-IR, the dataset-agnostic representation every later stage reads, as NumPy arrays
  without copying.
- `thought_embeddings.data`: one module per dataset for what only it has (`zuco1`: ZuCo 1.0's L2 files).

`init_logging` forwards the Rust crates' events to the Python logger `thought_embeddings`; `crates` lists where every
crate stands. Importing the package fills `os.environ` from the workspace's `.env` for every `THE_*` variable
the environment lacks or holds empty, and nothing else; a malformed file raises `OSError`.

Example:
    >>> import tempfile
    >>> import thought_embeddings
    >>> store = thought_embeddings.Store(tempfile.mkdtemp())
    >>> store.put_bytes('demo.note', 'note.txt', b'hello')[1]
    'created'
"""

import os

from ._native import CrateStatus, __version__, _dotenv_values, crates, init_logging

# Before the subpackages, so any default they read already sees `.env`. Empty counts as unset, as the Rust readers
# treat it; assigning `os.environ` also calls `putenv`, so the native code sees the same values.
for _name, _value in _dotenv_values():
    if _value and not os.environ.get(_name):
        os.environ[_name] = _value

from . import data, ingest, ir, store  # noqa: E402
from .store import Store, StoreError, StoreStatus

__all__ = [
    'CrateStatus',
    'Store',
    'StoreError',
    'StoreStatus',
    '__version__',
    'crates',
    'data',
    'ingest',
    'init_logging',
    'ir',
    'store',
]
