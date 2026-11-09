# thought_embeddings (Python)

The Python API of [thought-embeddings](../../README.md): a thin, typed layer over the Rust crates, so Python and the
`the` command line never diverge.

```sh
uv sync                    # builds the Rust extension with maturin (Python 3.14+)
uv run python -m pytest
```

| Distribution         | Import                              | Depends on |
| -------------------- | ----------------------------------- | ---------- |
| `thought-embeddings` | `thought_embeddings`, or `the`      | NumPy      |

`import the` gives the very same package, and `the.<module>` is the same module object, so `the.StoreError` catches
what `thought_embeddings` raises.

> [!WARNING]
> An unrelated PyPI project also installs a top-level `the`. If both are in one environment, write
> `import thought_embeddings as the`.

```mermaid
flowchart LR
  py["thought_embeddings<br/>(pure Python, typed)"] --> native["_native<br/>(PyO3 extension)"]
  native --> rust["the-store · the-ingest · the-ir · the-data"]
  rust --> store[("res/store")]
  store -. "NPY, memory-mapped" .-> py
```

Arrays come back as read-only memory maps of store files: no copy and no Rust in the read path.

## Modules

| Import                      | Holds                                                                         |
| --------------------------- | ----------------------------------------------------------------------------- |
| `thought_embeddings`        | `init_logging`, `crates`, `__version__`, and the store's names                |
| `thought_embeddings.store`  | `Store`, `StoreError`, `StoreStatus`                                          |
| `thought_embeddings.ingest` | `fetch`, `build`, `verify`, `source` (`SourceIndex`, `Unit`), `probe`, `DATASETS`, `IngestError` |
| `thought_embeddings.ir`     | `dataset`, `Dataset`, `Recording`, `content_id`, `IrError`                    |
| `thought_embeddings.data`   | native artifacts: `zuco` (`parse`, `corpus`, `Corpus`, `L2File`, shared by both ZuCo corpora); `zuco1`, `zuco2` (`parse`, `corpus` bound to one) |

Later phases add `verdict` and the rest the same way.

## The store

```python
import tempfile

from the import Store, crates

store = Store(tempfile.mkdtemp())  # scratch store; Store() opens the real one
key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')  # 'created', then 'hit'
print(store.status())
print(crates())  # where every crate stands
```

`Store()` resolves its root like the CLI: `$THE_STORE`, else `res/store` in this workspace (found even from another
folder), and nothing outside it. A remote tier is always passed explicitly. Also: `path`, `verify`, `pin`, `keys`,
`fingerprint(path)`, `group_hash(key, prefix)`, `sweep_staging()`.

## Datasets in THE-IR

```python
import the
from the import ir

store = the.Store()
zuco = the.ingest.build(store, 'zuco1')  # parse, lower, index, pin; fetch=True downloads first
print(sorted(zuco.capabilities))
print(zuco.missing(['neural.word_onset|neural.fixation']))  # what an experiment needs and this lacks

for event, samples in zuco.recording(0).epochs('fixation', 'eeg'):
    ...  # (rows, channels) float32 views into the store

texts = zuco.texts()  # content id -> (level, text)
assert ir.dataset(store, 'zuco1') == zuco  # read back without building
```

Every table is an NPY file (`events()`, `extents()`, `spans(stream)`, `part(stream, k)`, `features()`, ...), mapped
read-only and checked by Rust on open. Codes index `EVENT_KINDS`, `LEVELS`, `TIMINGS`, `ROLES`.

| Mistake                         | Raises       |
| ------------------------------- | ------------ |
| unknown stream                  | `KeyError`   |
| unknown event kind              | `ValueError` |
| artifact fails its checks       | `IrError`    |

## The engine

| Call                   | Does                                                                   |
| ---------------------- | ---------------------------------------------------------------------- |
| `fetch(store, id)`     | download published files: parallel, resumable, SHA-256 checked         |
| `build(store, id)`     | parse and lower once; a rerun is all hits                              |
| `verify(store, id)`    | native parse vs an independent reader's digests                        |
| `source(store, id)`    | the source index: one `Unit` per recording, with hashes and parity     |
| `probe(path)`          | any MAT file's schema, as a dict                                       |

Each call runs on a Rust worker thread, so **Ctrl-C works**: units in flight leave nothing behind, finished units
stay, and a rerun does only the rest. The source folder defaults to `$THE_DATA/<id>`, else `res/data/<id>`.

## The ZuCo corpora's native parse

```python
import the
from the.data import zuco1

corpus = zuco1.parse(the.Store())  # built once, ever
file = corpus.file('ZAB', 'NR')
eeg = file.eeg()  # (rows, 105) float32 numpy.memmap
sentence = file.sentence_eeg(0)  # a view into eeg
segment = file.segment_eeg(12)  # one fixation's (T, 105) EEG, or None
```

`zuco1.corpus(store)` reads without building; `zuco2` is the same for ZuCo 2.0 (float64 arrays). Every `L2File`
method and constant is in [docs/python.md](../../docs/python.md#the-zuco-readers-datazuco-zuco1-zuco2).

## Logging

```python
import logging

import the

logging.basicConfig(level=logging.INFO)
the.init_logging()  # Rust events -> logger `thought_embeddings.*`
```

Events are coarse (one per file or stage) and carry their fields as `record.the_fields`. `init_logging(forward=False)`
prints to stderr instead, with progress bars on a terminal. `$THE_LOG` takes `tracing` filter directives.

Disk-bound calls release the GIL, and the module is marked safe for free-threaded Python.

## Examples

Every script in [`examples/`](examples/) is listed, with its purpose and command, in
[docs/examples.md](../../docs/examples.md#python); [`examples/README.md`](examples/README.md) has the real-data commands.

## Layout

```text
src/                         the PyO3 extension `thought_embeddings._native`
  lib.rs                     module and submodules: store, ingest, ir, zuco
  {store,ingest,ir,zuco,logging}.rs   what each exports; convert.rs: Rust -> Python values
python/thought_embeddings/   the package: store/, ingest/, ir/, data/
  _native/*.pyi              generated stubs, never edited by hand
python/the/                  `import the`: alias shim + typing shells
tests/fixtures/zuco/         a two-file synthetic corpus (12 KB)
tests/fixtures/zuco-parity/  the independent reader's digests of it
tools/stub-gen               writes the stubs
```

## Stubs

Types and docs live once, in the Rust or Python source. The `.pyi` stubs are generated:

```mermaid
flowchart LR
  rs["Rust doc comments<br/>+ signatures"] --> so["built extension<br/>(experimental-inspect)"]
  so --> gen["tools/stub-gen<br/>(pyo3-introspection)"] --> pyi["_native/*.pyi<br/>ruff-formatted"]
```

```sh
uv run cargo run -p the-stub-gen             # rewrite the stubs after changing the Rust API
uv run cargo run -p the-stub-gen -- --check  # what scripts/check.sh runs: fail if stale
```

Rules that tests enforce:

- A new native export is re-exported by its subpackage (`tests/test_package.py`).
- A type PyO3 cannot infer goes in the signature as text:
  `#[pyo3(signature = (key) -> "typing.Literal['hashed', 'stamped']")]`.
- Docstrings are Google style; every `>>>` example runs against the fixture corpus (`tests/test_docstrings.py`),
  except the few marked `# doctest: +SKIP` that need real data or the network.
