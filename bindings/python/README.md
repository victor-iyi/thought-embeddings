# thought_embeddings (Python)

The Python API of [thought-embeddings](../../README.md). It is a thin, typed layer over the Rust crates, so Python
and the `the` command line never give different answers.

```sh
uv sync                    # builds the Rust extension with maturin (Python 3.14+)
uv run python -m pytest
```

| Distribution         | Import                         | Depends on |
| -------------------- | ------------------------------ | ---------- |
| `thought-embeddings` | `thought_embeddings`, or `the` | NumPy      |

`import the` gives the very same package. Docs and examples use that name. How the two names fit together, and what
to do if another package named `the` is installed, is in
[Python](../../docs/guide/python.md#one-package-two-names).

```mermaid
flowchart LR
  py["thought_embeddings<br/>(pure Python, typed)"] --> native["_native<br/>(PyO3 extension)"]
  native --> rust["the-store · the-ingest · the-ir · the-data"]
  rust --> store[("res/store")]
  store -. "NPY, memory-mapped" .-> py
```

Arrays come back as read-only views of store files. Nothing is copied, and no Rust runs when you read them.

## Modules

| Import       | Holds                                                                                                             |
| ------------ | ----------------------------------------------------------------------------------------------------------------- |
| `the`        | `init_logging`, `crates`, `CrateStatus`, `__version__`, and the store's names                                     |
| `the.store`  | `Store`, `Artifact`, `StoreError`, `StoreStatus`                                                                  |
| `the.ingest` | `fetch` (`FetchSummary`), `build`, `verify`, `source` (`SourceIndex`, `Unit`), `probe`, `DATASETS`, `IngestError` |
| `the.ir`     | `dataset`, `Dataset`, `Recording`, `Stream`, `content_id`, `normalize`, the code tables, `IrError`                |
| `the.data`   | native artifacts: `zuco` (`parse`, `corpus`, `Corpus`, `L2File`); `zuco1`, `zuco2` (bound to one corpus)          |

There is no module for views yet: the `the-view` crate has no Python API.

## The store

```python
import tempfile

from the import Store, crates

store = Store(tempfile.mkdtemp())  # scratch store; Store() opens the real one
key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')  # 'created', then 'hit'
print(store.status())
print(crates())  # where every crate stands
```

`Store()` finds its root the way the command line does: an absolute `$THE_STORE`, else `res/store` in the workspace.
The workspace is found from the working directory or from the package itself. Outside a workspace you must pass a
root.

`Store(root, remote=dir)` attaches a directory as a remote tier. An artifact missing locally is then fetched from it
instead of being made again. `Store()` attaches none.

| Call                       | Gives                                                                    |
| -------------------------- | ------------------------------------------------------------------------ |
| `put_bytes(kind, name, b)` | the key, and `'created'`, `'hit'`, `'fetched'` or `'raced'`              |
| `artifact(key)`            | the artifact, verified once: its `kind`, `files`, `dir` and `path(name)` |
| `path(key, name)`          | one file of it; verifies the artifact on every call                      |
| `verify(key)`              | `'stamped'` or `'hashed'`; a mismatch quarantines the artifact           |
| `verify_many(keys)`        | many at once: one `(key, how, error)` per key, past any failure          |
| `pin(name, key)`, `pins()` | names that `the store gc` keeps; Python has no `gc` of its own           |
| `keys()`                   | every artifact, oldest first; reads each manifest                        |
| `fingerprint(path)`        | the BLAKE3 of a file outside the store, cached                           |
| `group_hash(key, prefix)`  | the hash of one group of files, from the manifest alone: no file is read |
| `sweep_staging()`          | removes what interrupted producers left behind                           |
| `status()`, `root`         | counts (artifacts, bytes, pins, quarantine, staging); the store's folder |

### `verify_many`

`verify(key)` raises on the first bad artifact. `verify_many(keys)` checks several at a time and carries on.

```python
for key, how, error in store.verify_many(store.keys()):
    print(key[:8], how or error)
```

- You get one `(key, how, error)` per key, in the order you asked.
- For an artifact that passed, `how` is `'stamped'` or `'hashed'` and `error` is `None`.
- For one that did not, `how` is `None` and `error` says why. A file that does not match quarantines its artifact.
- `force=True` hashes every file, even one whose size and change time are unchanged.
- It runs on a worker thread, so Ctrl-C stops it before the next artifact.

A store opened inside the workspace but outside its `res/` folder raises a `UserWarning`: a store beside the code is
easy to lose track of.

## Datasets in THE-IR

```python
import the
from the import ir

store = the.Store()
zuco = the.ingest.build(store, 'zuco1')  # parse, lower, index, pin; fetch=True downloads first
print(sorted(zuco.capabilities))
print(zuco.missing(['neural.word_onset | neural.fixation']))  # what an experiment needs and this lacks

recording = zuco.recording(0)

for event, samples in recording.epochs('fixation', 'eeg'):
    ...  # (rows, channels) float32 views into the store

texts = zuco.texts()  # content id -> (level, text)
assert ir.dataset(store, 'zuco1') == zuco  # read back without building
```

Every table is an NPY file (`events()`, `extents()`, `spans(stream)`, `part(stream, k)`, `features()`, ...). It is
mapped read-only and checked by Rust when the recording opens. Codes index `EVENT_KINDS`, `LEVELS`, `TIMINGS` and
`ROLES`. A stream's `kind` is one of `STREAM_KINDS`. The dtype and shape of each reader are in
[Python](../../docs/guide/python.md#what-comes-back-as-an-array).

To read one event instead of every event of a kind:

| Call                             | Gives                                                                  |
| -------------------------------- | ---------------------------------------------------------------------- |
| `recording.epoch(event, stream)` | the event's samples in that stream, or `None`                          |
| `recording.children(event)`      | the events it is the parent of: a sentence's words, a word's fixations |
| `recording.text(event)`          | the content id of what it presents; look it up in `texts`              |

`zuco.recording(i)` returns the same object while you still hold it. So a recording is checked and mapped once.

| Mistake                     | Raises       |
| --------------------------- | ------------ |
| unknown stream              | `KeyError`   |
| unknown event kind          | `ValueError` |
| event row outside the table | `IndexError` |
| artifact fails its checks   | `IrError`    |

## The engine

| Call                | Does                                                        | Returns                     |
| ------------------- | ----------------------------------------------------------- | --------------------------- |
| `fetch(store, id)`  | downloads the published files: parallel, resumable, checked | a `FetchSummary`            |
| `build(store, id)`  | parses and lowers once; a rerun does no work                | the `ir.Dataset` it pinned  |
| `verify(store, id)` | checks the native parse against an independent reader       | the `SourceIndex` it pinned |
| `source(store, id)` | reads the source index: one `Unit` per recording            | a `SourceIndex`, or `None`  |
| `probe(path)`       | reads a MAT v5 file's schema (a v7.3 file is refused)       | a `Probe`                   |

How the engine works underneath is in [The ingest engine](../../docs/ingest/README.md).

- The source folder defaults to `$THE_DATA/<id>`, else `res/data/<id>`. The reference folder for `verify` defaults to
  `$THE_PARITY/<id>`, else `res/parity/<id>`.
- `fetch`, `build` and `verify` run on a Rust worker thread, and so do the lookups behind `source` and `ir.dataset`.
  So **Ctrl-C works**: units that were running leave nothing behind, finished units stay, and a rerun does only the
  rest.
- `build` and `verify` return the index they just pinned. They do not read it back from the store.
- `verify` raises `IngestError` if a unit failed, or if a unit has no reference digest. Pass `allow_missing=True` to
  accept a partial check; the dataset then stays unverified. The rule and the message are the engine's, the same as
  `the ingest verify`.
- `fetch(..., downloads=n)` and `build(..., fetch=True, downloads=n)` set how many files download at once: at most
  6, which is also the default.
- `fetch` no longer takes `jobs=`: the option is `downloads=`, and the old name raises `TypeError`. (The command
  line still reads `the ingest fetch --jobs` as `--downloads`.)
- `build(..., downloads=n)` without `fetch=True` raises `ValueError`, as `the ingest build --downloads` is refused
  without `--fetch`.

### `FetchSummary`

`fetch` returns a `FetchSummary`. It reads as the sequence of its files (`len`, indexing, iteration).

| Field         | Meaning                                                                                  |
| ------------- | ---------------------------------------------------------------------------------------- |
| `root`        | the source folder                                                                        |
| `files`       | every file the adapter reads, each with `path`, `bytes` and `outcome`                    |
| `downloaded`  | bytes of the files this run completed, the part a resumed file already had included      |
| `transferred` | bytes this run received from the hosts                                                   |
| `leftovers`   | partial downloads (`*.part` and the state beside one) that no fetched file will complete |
| `seconds`     | how long the fetch took                                                                  |

- An `outcome` is `'present'`, `'downloaded'` or `'resumed'`.
- `transferred` is less than `downloaded` when a file was resumed. It is more when a host would not resume and sent
  a file again from its start.
- `leftovers` are paths relative to `root`. They are reported, never removed.
- A rerun that found everything in place shows every outcome `'present'`, `downloaded == 0` and `transferred == 0`.

### The native build record

`the.ingest.build` wraps `the.ingest._native.build`, which returns a plain dict of what the run did:

| Key                        | Meaning                                                                        |
| -------------------------- | ------------------------------------------------------------------------------ |
| `dataset`, `key`, `source` | the dataset id, the dataset index's key, the source index's key                |
| `parsed`, `lowered`        | units parsed and lowered by this run                                           |
| `raced`                    | parses and lowerings done twice, because another run published the same first  |
| `nothing_done`             | true when every artifact was already in the store                              |
| `capabilities`, `unmet`    | what the data allows; what `datasets/registry.toml` expects and the data lacks |

`raced` is normally 0. A capability in `unmet` makes `build` emit a `UserWarning`.

## The ZuCo corpora's native parse

```python
import the
from the.data import zuco1

corpus = zuco1.parse(the.Store())  # built once, ever
file = corpus.file('ZAB', 'NR')
eeg = file.eeg()  # (rows, 105) float32 numpy.memmap
sentence = file.sentence_eeg(0)  # a plain array that views eeg: no copy
segment = file.segment_eeg(12)  # one fixation's (T, 105) EEG, or None
```

`zuco1.corpus(store)` reads without building. `zuco2` is the same for ZuCo 2.0, with `float64` arrays. Every `L2File`
method and constant is in [Python](../../docs/guide/python.md#the-zuco-readers-datazuco-zuco1-zuco2).

## Logging

```python
import logging

import the

logging.basicConfig(level=logging.INFO)
the.init_logging()  # Rust events -> logger `thought_embeddings.*`
```

- Events are coarse: one per file or stage, never per sample.
- Each record carries the event's fields as `record.the_fields` and its Rust target as `record.the_target`.
- `init_logging(forward=False)` prints to stderr instead, with progress bars on a terminal.
- `$THE_LOG` takes `tracing` filter directives.
- A second call changes nothing and returns `False`.

Calls that touch the disk release the interpreter, and the module is marked safe for free-threaded Python.

## Examples

The nine scripts in [`examples/`](examples/) each show one thing: `store_basics.py`, `pins_and_errors.py`,
`remote_tier.py`, `crate_status.py`, `ingest_corpus.py`, `read_ir.py`, `sentence_eeg.py`, `probe_mat.py` and
`verify_parity.py`. Run one from `bindings/python` as `uv run python examples/<name>`; each takes `--help`.

`tests/test_examples.py` runs them all. What each shows, and its command, is in
[Examples](../../docs/guide/examples.md). [`examples/README.md`](examples/README.md) has the real-data commands.

## Layout

```text
src/                         the PyO3 extension `thought_embeddings._native`
  lib.rs                     module and submodules: store, ingest, ir, zuco
  store/, ingest/, {ir,zuco,logging}.rs   what each exports
  convert.rs                 Rust -> Python values
  cancel.rs                  long jobs on a worker thread, stopped by Ctrl-C
  error.rs                   the shape every exception class shares
python/thought_embeddings/   the package: store/, ingest/, ir/, data/
  _native/*.pyi              generated stubs, never edited by hand
python/the/                  `import the`: alias shim + typing shells
examples/                    the scripts above
tests/fixtures/zuco/         a two-file synthetic corpus
tests/fixtures/zuco-parity/  the independent reader's digests of it
tools/stub-gen               writes the stubs
```

## Stubs

Types and docs live once, in the Rust or Python source. The `.pyi` [stubs](../../docs/glossary.md#stub) are
generated:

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
- A new module of the package gets a typing shell under `python/the` (`tests/test_alias.py`).
- A type PyO3 cannot infer goes in the signature as text:
  `#[pyo3(signature = (key) -> "typing.Literal['hashed', 'stamped']")]`.
- Docstrings are Google style. Every `>>>` example runs against the fixture corpus (`tests/test_docstrings.py`),
  except the few marked `# doctest: +SKIP` that need real data or the network.
