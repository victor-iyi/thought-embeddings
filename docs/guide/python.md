# Python: `import the`

The [Python package](../glossary.md#python-package) is a thin, typed layer over the Rust crates. It uses the same
[store](../glossary.md#store), the same engine and the same file readers as the `the` command line, so the two cannot
drift apart.

This page is the guide: the two names, what each call gives back, the ZuCo readers, and a session that runs. The
package's own reference is [`bindings/python/README.md`](../../bindings/python/README.md). Install commands are in
[Usage](usage.md).

On this page:

- [One package, two names](#one-package-two-names)
- [The same thing three ways](#the-same-thing-three-ways)
- [What comes back as an array](#what-comes-back-as-an-array)
- [The ZuCo readers: data.zuco, zuco1, zuco2](#the-zuco-readers-datazuco-zuco1-zuco2)
- [A session that runs](#a-session-that-runs)
- [Training, runs and the dashboard](#training-runs-and-the-dashboard)
- [What is not in Python](#what-is-not-in-python)

## One package, two names

The distribution is `thought-embeddings`. You can import it as `thought_embeddings` or as `the`. Docs and examples
use `the`, so Python reads like the command line.

```mermaid
flowchart LR
  user["import the"] --> shim["python/the/__init__.py: alias shim"]
  shim -->|"sys.modules"| pkg["thought_embeddings"]
  pkg --> store["store"]
  pkg --> ingest["ingest"]
  pkg --> ir["ir"]
  pkg --> data["data"]
  data --> zuco["data.zuco: Corpus, L2File"]
  data --> z1["data.zuco1: DATASET, parse, corpus"]
  data --> z2["data.zuco2: DATASET, parse, corpus"]
  z1 --> zuco
  z2 --> zuco
```

How the [shim](../glossary.md#shim) works (`bindings/python/python/the/__init__.py`):

1. `import the` imports `thought_embeddings`, which loads every submodule.
2. The shim gives each loaded `thought_embeddings.<name>` a second name, `the.<name>`, in `sys.modules`.
3. It replaces its own entry with the package.

So `the is thought_embeddings`, and `the.data.zuco is thought_embeddings.data.zuco`. There is one module object per
name and one class per error: `the.StoreError` catches what `thought_embeddings` raises.

The other files under `python/the/` (`the/ir/stream.py`, `the/data/zuco/file.py`, ...) are typing shells. Type
checkers read them. Python never runs them. `tests/test_alias.py` checks that every module has one.

> [!WARNING]
> An unrelated PyPI project also installs a top-level `the`. If both are in one environment, write
> `import thought_embeddings as the`.

Importing the package also reads the workspace's `.env`. It fills `os.environ` for each `THE_*` variable that is
unset or empty, and nothing else.

## The same thing three ways

| To do this                   | Python                         | Rust                         | Command line                       |
| ---------------------------- | ------------------------------ | ---------------------------- | ---------------------------------- |
| open the workspace's store   | `the.Store()`                  | `the::open_store`            | the default of every command       |
| download a dataset           | `the.ingest.fetch(store, id)`  | `the_ingest::fetch`          | `the ingest fetch --dataset <id>`  |
| build it, once               | `the.ingest.build(store, id)`  | `the_ingest::build`          | `the ingest build --dataset <id>`  |
| check its parse              | `the.ingest.verify(store, id)` | `the_ingest::verify`         | `the ingest verify --dataset <id>` |
| see what is built            | `the.ingest.source(store, id)` | `the_ingest::pinned_source`  | `the ingest status --dataset <id>` |
| read it as THE-IR            | `the.ir.dataset(store, id)`    | `the_ingest::pinned_dataset` | none                               |
| survey a MAT v5 file         | `the.ingest.probe(path)`       | `the_ingest::probe`          | `the ingest probe <file>`          |
| check artifacts on disk      | `store.verify_many(keys)`      | `Store::verify_many`         | `the store verify`                 |
| see where every crate stands | `the.crates()`                 | `the::CRATES`                | `the bench`                        |
| plan an experiment           | `the.train.plan(store, exp, dataset)` | `the_train::plan`        | `the train plan <exp> --dataset <id>` |
| train one run                | `the.train.run(store, spec)`   | `the_train::run`             | `the train run ...`                |
| pause a live run             | `run.pause()`                  | `the_runs::request`          | `the runs pause <run>`             |
| read a run's events          | `run.events()`                 | `the_runs::RunReader`        | `the runs events <run>`            |
| write a snapshot             | `the.dash.snapshot(store, path, plan=p)` | `the_dash::snapshot` | `the dash snapshot --plan <p> --out <file>` |
| warm a device for a dataset  | `the.compute.warm(store, 'demo', 'demo')` | `the_train::warm`     | `the devices warm demo --dataset demo` |
| embed with a finished run    | `the.nn.embed(store, run)`     | `the_train::embed`           | `the embed <run>`                  |
| export a run's weights       | `the.weights.export(store, run, 'm.onnx', format='onnx')` | `the_train::export` | `the weights export <run> --format onnx --out m.onnx` |

`id` is a dataset id. `the.ingest.DATASETS` lists the ids that have an adapter.

## What comes back as an array

Every table and every column of samples is an NPY file inside a store [artifact](../glossary.md#artifact). Python maps
the file read-only. Nothing is copied, and no Rust code runs when you read it. The arrays are read-only because store
files never change.

Readers come in two kinds:

| Kind              | Returns                                 | Examples                                                             |
| ----------------- | --------------------------------------- | -------------------------------------------------------------------- |
| a whole file      | a read-only `numpy.memmap`              | `Recording.part`, `events`, `extents`, `spans`; `L2File.eeg`, `et`   |
| a piece of a file | a plain `numpy.ndarray` view of the map | `Recording.span`, `extent`, `epoch`, `epochs`; `L2File.sentence_eeg` |

A view is still zero-copy. It only drops the `memmap` subclass. One exception: an event stored in several extents
comes back joined, which is a copy.

`Recording` readers (`bindings/python/python/thought_embeddings/ir/recording.py`):

| Call                             | Gives                                                               | dtype     |
| -------------------------------- | ------------------------------------------------------------------- | --------- |
| `part(stream, k)`                | part `k` of a stream's samples, `(rows, channels)`                  | `float32` |
| `spans(stream)`                  | the stream's span table                                             | `int64`   |
| `span(stream, i)`                | one span's samples                                                  | `float32` |
| `events()`, `extents()`          | the event table and the extent table                                | `int64`   |
| `event_texts()`                  | each event's text id and word id (two content ids; 0 for none)      | `uint64`  |
| `features()`                     | per-event features, or `None`                                       | `float32` |
| `epochs(kind, stream)`           | an iterator of `(event, samples)` for every event of a kind         | `float32` |
| `epoch(event, stream)`           | one event's samples in that stream, or `None`                       | `float32` |
| `children(event)`, `text(event)` | a list of event ids; a content id (plain Python values, not arrays) | none      |

NumPy is imported by the first array reader, not by `import the`. So a script that only uses the store starts fast.

## The ZuCo readers: data.zuco, zuco1, zuco2

`the.ir` reads any dataset. `the.data` holds only what one dataset family has of its own: its native parse. For ZuCo
that is [L2](../glossary.md#l2) ([ZuCo L2](../datasets/zuco/l2.md)). Both corpora share one L2 layout, so one
reader serves both.

|                                               | `the.data.zuco1`                                     | `the.data.zuco2`       |
| --------------------------------------------- | ---------------------------------------------------- | ---------------------- |
| `DATASET`                                     | `'zuco1'`                                            | `'zuco2'`              |
| `parse(store, source_dir=None, *, jobs=None)` | builds once, returns a `zuco.Corpus`                 | the same for `'zuco2'` |
| `corpus(store)`                               | reads without building; `None` if it was never built | the same for `'zuco2'` |
| sample dtype                                  | `float32`                                            | `float64`              |

A `zuco.Corpus` has `dataset`, `key`, `verified`, `files` and `index`. It has a length and can be iterated. It also
has `file(subject, task)`, `all_pass()` and `require_verified()`. It holds one `zuco.L2File` per results file:

| `L2File` method                              | Returns                                                         |
| -------------------------------------------- | --------------------------------------------------------------- |
| `eeg()`, `eeg_own()`, `eeg_prefix()`, `et()` | the sample columns, `(rows, 105)` or `(rows, 4)`, memory-mapped |
| `sentence_table()`, `segment_table()`        | the two index tables (`uint64` and `int64`), memory-mapped      |
| `sentence_eeg(i)`                            | sentence `i`'s rows of `eeg()`, a view                          |
| `segment_kind(i)`                            | `'absent'`, `'slice'`, `'prefix_slice'`, `'own'` or `'other'`   |
| `segment_eeg(i)`, `segment_et(i)`            | one fixation's samples, a view into one column, or `None`       |
| `report()`                                   | `report.json` as a dict                                         |
| `path(relative)`                             | the path of one file of the L2 artifact                         |

Constants in `the.data.zuco`: `DATASETS`, `SEGMENT_KINDS`, `ET_KINDS`, `SENTENCE_COLUMNS`, `SEGMENT_COLUMNS`,
`EEG_CHANNELS` (105) and `ET_CHANNELS` (4). They come from the Rust layout, so Python and Rust cannot disagree.

## A session that runs

Run this from `bindings/python` after `uv sync`. It uses the two-file test fixture that is committed in
`tests/fixtures`. It builds the fixture into a scratch store, checks it against the committed reference digests, and
reads it both as THE-IR and as L2.

```python
import tempfile
from pathlib import Path

import the
from the.data import zuco, zuco1

fixtures = Path('tests/fixtures')                       # run from bindings/python
store = the.Store(tempfile.mkdtemp())                   # a scratch store; the.Store() opens res/store

dataset = the.ingest.build(store, 'zuco1', fixtures / 'zuco')
index = the.ingest.verify(store, 'zuco1', fixtures / 'zuco-parity')
print(len(dataset.recordings), 'recordings, verified:', index.verified)
print(sorted(dataset.capabilities)[:4])

recording = dataset.recording(0)
event, samples = next(iter(recording.epochs('fixation', 'eeg')))
print(samples.shape, samples.dtype)

corpus = zuco1.corpus(store)                            # the L2 parse behind it, no rebuild
file = corpus.file('ZAA', 'NR')
print(corpus.dataset, file.eeg().shape, file.eeg().dtype)
print(file.segment_kind(0), file.segment_eeg(0).shape)
print(zuco.DATASETS, zuco.SEGMENT_KINDS)
print(the is __import__('thought_embeddings'), the.data.zuco is __import__('thought_embeddings').data.zuco)
```

It prints this (the fixture is ZuCo 1.0 shaped):

```text
2 recordings, verified: True
['events.word', 'gaze.features', 'gaze.stream', 'montage.positions']
(3, 105) float32
zuco1 (11, 105) float32
slice (3, 105)
('zuco1', 'zuco2') ('absent', 'slice', 'prefix_slice', 'own', 'other')
True True
```

On real data, `the.data.zuco2.parse(the.Store())` builds ZuCo 2.0 from `res/data/zuco2` (or `$THE_DATA/zuco2`), and
its sample arrays are `float64`.

The scripts in `bindings/python/examples` each show one thing. They are listed in [Examples](examples.md):
`store_basics.py`, `remote_tier.py`, `pins_and_errors.py`, `crate_status.py`, `ingest_corpus.py`, `read_ir.py`,
`sentence_eeg.py`, `probe_mat.py`, `verify_parity.py`, `train_batches.py` and `verdict_scorecard.py`.

## Views

`thought_embeddings.view` (or `the.view`) mirrors the Rust crate `the-view` class for class: `View`, `Epochs`,
`Nan`, `Masks`, `Splits`, `Frame`, `Fitted`, `Batch` and `BandPower`. Everything runs in Rust. Every table is a read-only NumPy
array over the mapped artifact or a Rust buffer, with no copy. Closed choices are strings, typed as `Literal` in the
stubs. [Frames, fits and batches](../views/frames.md#python) shows the path from epochs to a batch.

`the.view.synthetic(store, kind, id)` builds a small made-up dataset, so the views run without any data.

## Training, runs and the dashboard

Three modules train and read runs: `the.train` (`parts`, `Recipe`, `catalog`, `plan`, `scratch`, `run`, `matrix`,
`Exec`), `the.runs` (`ls`, `open` with `Run`, `Event` and `Series`, `summary`, `verify`) and `the.dash` (`serve`,
`snapshot`). They need no tensor library of your own and no download: `the.demo_workspace(root)` writes a
[demo workspace](../glossary.md#demo-workspace) of synthetic data. The catalogue and the registry are found from the
working directory, so a call that reads them runs inside `contextlib.chdir(demo.root)`. The store is always passed.

[Training from Python](python-training.md) walks through them, with the six scripts that show each one
(`train_scratch.py`, `swap_a_part.py`, `watch_a_run.py`, `read_a_run.py`, `log_to_tensorboard.py`,
`dashboard_snapshot.py`).

## What is not in Python

- **Garbage collection.** The Python store can pin, but it has no `gc`. `the store gc` on the command line collects.
- **Writing adapters.** An adapter is Rust ([Adding a dataset](../datasets/adding-a-dataset.md)). Python runs the
  adapters that exist.
