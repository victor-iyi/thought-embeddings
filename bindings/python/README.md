# zte (Python)

The Python API of [zte-rs](../../README.md). The Rust crates do the work; this package is a thin, typed layer over
them, so the Python API and the `zte-rs` command line never diverge.

```sh
uv sync          # builds the extension with maturin (Python 3.14+)
uv run python -m pytest
```

The distribution is `zte-rs`, the import name is `zte`, and it depends on NumPy. It is organised by area, one
subpackage per Rust crate that has a Python face:

| Import       | What it holds                                                                                             |
| ------------ | --------------------------------------------------------------------------------------------------------- |
| `zte`        | `init_logging`, `crates`, `__version__`, and the store's names re-exported (`from zte import Store`)      |
| `zte.store`  | `Store`, `StoreError`, `StoreStatus`: the content-addressed store                                         |
| `zte.ingest` | `parse`, `corpus`, `probe`, `CorpusIndex`, `IngestedFile`, `IngestError`: the ZuCo corpus as NumPy arrays |

Later phases add `zte.data`, `zte.verdict` and so on in the same way.

## The store

```python
import tempfile

from zte import Store, StoreError, crates

store = Store(tempfile.mkdtemp())  # a scratch store; Store() opens the real one
key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')  # 'created' the first time, then 'hit'
print(store.status())
print(crates())  # where every crate stands against the implementation plan
```

`zte.Store()` with no root opens the store `zte-rs` uses, from any folder: `$ZTE_STORE` (absolute), else
`res/store` in the enclosing checkout, else `zte-rs/store` in the user's data directory. A remote tier is always
passed explicitly. Besides `put_bytes`, `path`, `verify`, `pin` and `keys`, a store offers `fingerprint(path)` (a
source file's BLAKE3, cached until the file changes), `group_hash(key, prefix)` (the early-cutoff key of one group of
an artifact's files) and `sweep_staging()`. Store failures raise `StoreError`.

## The corpus

```python
import zte
from zte.ingest import parse

index = parse(zte.Store())  # res/data/zuco, each file once, ever; a rerun is all hits
file = index.file('ZAB', 'NR')
eeg = file.eeg()  # (rows, 105) float32, a read-only numpy.memmap: no copy, no Rust in the way
sentence = file.sentence_eeg(0)  # a view into eeg
segment = file.segment_eeg(12)  # one fixation's (T, 105) EEG, or None when it has none
```

`parse` runs the Rust pipeline on a worker thread and waits for it, so Ctrl-C works: the parse is cancelled, files in
flight leave nothing behind, finished files stay in the store and a rerun parses only the rest; a second Ctrl-C stops
waiting for the files in flight. `corpus` defaults to
`$ZTE_CORPUS`, else `res/data/zuco` in the checkout. `zte.ingest.corpus(store)` reads the pinned index without parsing, and `probe(path)` dumps any MAT
file's schema as a dict.

Every L2 column is an NPY file, so each reader is `numpy.load(path, mmap_mode='r')` and a slice of it. A fixation
segment is a view into the sentence buffer that holds its rows (`'slice'`) or into `eeg_own()` (`'own'`); a
`'prefix_slice'` ends one buffer and continues in `eeg_own()`, so `segment_eeg` concatenates it into a new array, the
one reader that copies.

NumPy is imported by the first array reader, not by `import zte`, so store-only scripts start without it.

## Logging

```python
import logging

import zte

logging.basicConfig(level=logging.INFO)
zte.init_logging()  # Rust events at INFO (the default) and above reach the logger `zte` (zte.ingest.pipeline, ...)
```

Events are coarse (one per file or stage, never per sample) and carry their fields as `record.zte_fields`. A
dependency's warnings go to its own logger (`hyper.client`, say), never under `zte`. With
`init_logging(forward=False)` they are printed to stderr instead, with progress bars when stderr is a terminal.
`$ZTE_LOG` overrides the level with `tracing` filter directives. A second call changes nothing.

[`examples/`](examples/README.md) has runnable walkthroughs of the store, the remote tier, pins and errors, and the
corpus. Calls that touch the disk release the interpreter, and the module is marked safe for free-threaded Python.

## Layout and stubs

```text
src/lib.rs                  the extension module `zte.zte` and its submodules `store` and `ingest` (PyO3)
src/{store,ingest,logging}.rs  what each exports
python/zte/__init__.py      the package: re-exports the root and the store
python/zte/store/           the `zte.store` subpackage
python/zte/ingest/          the `zte.ingest` subpackage: typed index and NumPy readers, in Python
python/zte/zte/*.pyi        stubs of the native module: generated, never edited by hand
tests/fixtures/zuco/        a two-file synthetic corpus (12 KB) from `cargo run -p zte-ingest --example zuco_fixture`
tools/stub-gen              writes the stubs from the built extension
```

PyO3's `experimental-inspect` feature records every class, function, signature and docstring in the built library, and
`tools/stub-gen` reads them back (with `pyo3-introspection`) into the stub-only package `python/zte/zte/`, formatted by
ruff; type checkers read it, while Python, finding no `__init__.py` there, imports the compiled module. The pure-Python
subpackages carry their own inline annotations (and `py.typed`). Types and docs therefore live once, in the Rust source
or the Python source. After changing the Rust API, regenerate and commit the stubs:

```sh
uv run cargo run -p zte-stub-gen            # rewrite python/zte/zte/*.pyi (and remove stubs of modules now gone)
uv run cargo run -p zte-stub-gen -- --check # what scripts/check.sh runs: fail if a stub is stale
```

stub-gen reads the extension `uv` installed in `python/zte/` (`uv run` rebuilds it first when a Rust source changed),
or one given with `--library <path>`, and builds `zte-py` itself only when neither exists.

A new native export must be re-exported by its subpackage too (`tests/test_package.py` checks this). A Python type
PyO3 cannot infer goes in the signature as text, for example
`#[pyo3(signature = (key) -> "typing.Literal['hashed', 'stamped']")]`. Docstrings, in Rust and Python alike, follow the
Google style: a summary, then `Args`, `Returns`, `Raises` and `Example`.
