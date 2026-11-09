# Python: `thought_embeddings`, also `import the`

The Python package is a thin, typed layer over the Rust crates: the same store, engine, IR and ZuCo readers the `the`
command line uses, so the two never diverge. Arrays come back as read-only memory maps of store files, with no copy and
no Rust in the read path. Install and test commands are in [USAGE.md](USAGE.md#python). The package's own reference,
[`bindings/python/README.md`](../bindings/python/README.md), lists its [modules](../bindings/python/README.md#modules)
and its [file layout](../bindings/python/README.md#layout); this page shows how the two names fit together, the ZuCo
readers' full API, and a session that runs.

- [One package, two names](#one-package-two-names)
- [The ZuCo readers: data.zuco, zuco1, zuco2](#the-zuco-readers-datazuco-zuco1-zuco2)
- [A session that runs](#a-session-that-runs)

## One package, two names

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
  zuco --> native["_native.zuco: layout constants"]
  ingest --> native2["_native.ingest"]
  native --> rust["the::data::zuco::layout"]
```

`import the` imports `thought_embeddings`, which loads every submodule, then aliases each loaded
`thought_embeddings.<name>` as `the.<name>` in `sys.modules` and replaces its own entry with the package
(`python/the/__init__.py`). So `the is thought_embeddings`, and `the.data.zuco is thought_embeddings.data.zuco`: one
module object per name, one class per error. The files beside the shim (`the/data/zuco.py`, ...) are typing shells
that Python never runs; `tests/test_alias.py` checks every module has one. Everything dataset-agnostic is in `ingest`
and `ir`; `data` holds only what a dataset family has of its own, its native parse.

## The ZuCo readers: data.zuco, zuco1, zuco2

One reader serves both corpora because they share one L2 layout ([datasets/zuco-l2.md](datasets/zuco-l2.md)). A
file's sample arrays keep its precision.

|                                               | `the.data.zuco1`                                                             | `the.data.zuco2`       |
| --------------------------------------------- | ---------------------------------------------------------------------------- | ---------------------- |
| `DATASET`                                     | `'zuco1'`                                                                    | `'zuco2'`              |
| `parse(store, source_dir=None, *, jobs=None)` | `zuco.parse(store, 'zuco1', ...)`: builds once, returns `zuco.Corpus`        | the same for `'zuco2'` |
| `corpus(store)`                               | `zuco.corpus(store, 'zuco1')`: reads without building, `None` if never built | the same for `'zuco2'` |
| sample dtype                                  | `float32`                                                                    | `float64`              |

`zuco.Corpus` (`dataset`, `key`, `verified`, `files`; `len`, iteration, `file(subject, task)`, `all_pass`,
`require_verified`) holds one `zuco.L2File` per results file:

| `L2File` method                              | Returns                                                          |
| -------------------------------------------- | ---------------------------------------------------------------- |
| `eeg()`, `eeg_own()`, `eeg_prefix()`, `et()` | the sample columns, `(rows, 105)` or `(rows, 4)`, memory-mapped  |
| `sentence_table()`, `segment_table()`        | `index/sentences.npy` (`uint64`), `index/segments.npy` (`int64`) |
| `sentence_eeg(i)`                            | sentence `i`'s rows of `eeg()`, a view                           |
| `segment_kind(i)`                            | `'absent'`, `'slice'`, `'prefix_slice'`, `'own'` or `'other'`    |
| `segment_eeg(i)`, `segment_et(i)`            | one fixation's samples, a view into one column, or `None`        |
| `report()`                                   | `report.json` as a dict                                          |

Constants from `_native.zuco`: `DATASETS`, `SEGMENT_KINDS`, `ET_KINDS`, `SENTENCE_COLUMNS`, `SEGMENT_COLUMNS`,
`EEG_CHANNELS` (105), `ET_CHANNELS` (4). NumPy is imported by the first array reader, not by `import the`.

## A session that runs

Run from `bindings/python` after `uv sync`. It builds the committed two-file fixture into a scratch store, verifies it
against the committed scipy digests, and reads it both as THE-IR and as L2:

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

Its output (`uv run python <that file>`):

```text
2 recordings, verified: True
['events.word', 'gaze.features', 'gaze.stream', 'montage.positions']
(3, 105) float32
zuco1 (11, 105) float32
slice (3, 105)
('zuco1', 'zuco2') ('absent', 'slice', 'prefix_slice', 'own', 'other')
True True
```

On real data, `the.data.zuco2.parse(the.Store())` builds ZuCo 2.0 from `res/data/zuco2` (or `$THE_DATA/zuco2`) and
its arrays are `float64`; the bundled fixture is ZuCo 1.0 only. More scripts: [examples.md](examples.md#python).
