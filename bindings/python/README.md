<!-- markdownlint-disable no-inline-html first-line-h1 no-blanks-blockquote -->
<div align="center">

# thought-embeddings for Python

**`import the`: the whole Rust core, typed, from Python.**

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![NumPy views](https://img.shields.io/badge/arrays-NumPy_views,_no_copy-013243?logo=numpy&logoColor=white)](#the-store)
[![PyO3](https://img.shields.io/badge/binding-PyO3-b7410e?logo=rust&logoColor=white)](src)

</div>

The Python API of [thought-embeddings](../../README.md), a universal neural codec: any neural signal in, one shared
space out. It is a thin, typed layer over the Rust crates, so Python and the `the` command line never give different
answers: the same store, the same keys, the same scorecards.

```mermaid
flowchart LR
  py["thought_embeddings<br/>(pure Python, typed)"] --> native["_native<br/>(PyO3 extension)"]
  native --> rust["the-store · the-ir · the-view · the-verdict · the-train · the-runs · the-dash · ..."]
  rust --> store[("res/store")]
  store -. "NPY, memory-mapped" .-> py
```

Arrays come back as read-only views of store files. Nothing is copied, and no Rust runs when you read them.

## Install

```sh
uv sync                    # builds the Rust extension with maturin (Python 3.14+)
uv run python -m pytest    # the package's tests
```

| Distribution         | Import                         | Depends on |
| -------------------- | ------------------------------ | ---------- |
| `thought-embeddings` | `thought_embeddings`, or `the` | NumPy      |

> [!TIP]
> `import the` gives the very same package, and docs and examples use that name. If another package named `the` is
> installed, write `import thought_embeddings as the`.
> [Python: one package, two names](../../docs/guide.md#one-package-two-names) has the details.

> [!NOTE]
> A virtual environment is not relocatable. After moving or copying the repository, make it again:
> `uv venv --clear && uv sync`.

## A first session

No data and no download: the [demo workspace](../../docs/glossary.md#demo-workspace) holds six synthetic readers and a
tiny text encoder.

```python
import contextlib
import tempfile

import the

demo = the.demo_workspace(tempfile.mkdtemp())
store = the.Store(demo.store)

# A dataset in THE-IR: the same calls read zuco1, zuco2 or any dataset an adapter lowers.
data = the.ir.dataset(store, 'demo')
print(data.subjects, sorted(data.capabilities))  # ('S1', ..., 'S6') ['montage.positions', ...]
texts, recording = data.texts(), data.recording(0)
for event, eeg in recording.epochs('sentence', 'eeg'):  # (samples, channels) float32, read-only
    print(texts[recording.text(event)], eeg.shape)  # ('sentence', 'rain fell all night') (100, 4)
    break

# Train: one run per held-out subject.
with contextlib.chdir(demo.root):  # the catalogue is found from the working directory
    plan = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])  # the keys `the train plan` prints
    run = the.train.run(store, plan[0], device='flex')  # blocks; Ctrl-C stops it with its state kept

print(run.report()['text'])  # Verdict's own scorecard: every metric with its basis and floors
```

The catalogue and the registry are found from the working directory; the store is always passed.

## Modules

| Import        | Holds                                                                                                                                              |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `the`         | `init_logging`, `__version__`, `demo_workspace`, and the store's names                                                                             |
| `the.store`   | `Store`, `Artifact`, `StoreError`, `StoreStatus`                                                                                                   |
| `the.ingest`  | `fetch` (`FetchSummary`), `build`, `verify`, `source` (`SourceIndex`, `Unit`), `probe`, `DATASETS`, `IngestError`                                  |
| `the.ir`      | `dataset`, `Dataset`, `Recording`, `Stream`, `content_id`, `normalize`, the code tables, `IrError`                                                 |
| `the.data`    | native artifacts: `zuco` (`parse`, `corpus`, `Corpus`, `L2File`); `zuco1`, `zuco2` (bound to one corpus)                                           |
| `the.view`    | `View`, `Epochs`, `Masks`, `Splits`, `Frame`, `Fitted`, `Batch`, `Batches`, `synthetic`, `ViewError`                                               |
| `the.verdict` | `Embeddings`, `Readings`, `score`, `loso`, `floors`, `Scorecard`, `Metric`, `Loso`, `VerdictError`                                                 |
| `the.compute` | `devices`, `resolve`, `warm` (`WarmReport`, `WarmedRun`, `WarmShape`, `WarmTile`), `BACKENDS`, `BUILT`, `ComputeError`                             |
| `the.models`  | `registry`, `entry`, `status`, `pin`, `fetch`, `add`, `verify`, `parity`, `ModelError`                                                             |
| `the.text`    | `targets` (`TextTargets`), `pieces`, `encode`, `tokenize`, `TextError`                                                                             |
| `the.nn`      | `describe`, `cost`, `embed` (computes when the store lacks it; `Embedded` with `readings`), `NnError`                                              |
| `the.weights` | `formats`, `inspect`, `load`, `export` (`bpk`, `safetensors`, `torch`, `onnx`; Burn or PyTorch names; optimiser state), `to_torch`, `WeightsError` |
| `the.train`   | `parts`, `Recipe`, `catalog`, `plan` (`Plan`, `PlannedRun`), `scratch` (`RunSpec`), `run`, `matrix`, `Exec`, `TrainError`                          |
| `the.runs`    | `ls` (`RunSummary`), `open` (`Run`, `Event`, `Series`), `summary`, `verify` (`LineageReport`), `RunsError`                                         |
| `the.dash`    | `serve` (`Dashboard`), `snapshot`, `DashError`                                                                                                     |
| `the.aio`     | the awaitable twin of every long call, one module per area (`the.aio.ingest.fetch`, `the.aio.train.plan`)                                          |

> [!IMPORTANT]
> Inside a coroutine, use the `the.aio` name. The blocking one would block the event loop. Every long call also takes
> `cancel=`.

## Training

- Training runs on a thread of the extension, with the interpreter released. `run(..., wait=False)` returns at once;
  `run.wait()` waits, and `run.events(follow=True)` reads new events as they are written. No callback runs per step.
- Ctrl-C while waiting is a stop: the run finishes its update and publishes a state, then `KeyboardInterrupt` is
  raised. The same call again continues the run.
- `run.pause()`, `run.resume()`, `run.stop()` and `run.seal()` send the requests `the runs pause` sends.
- `recipe.replace({'loss.band': 2})` swaps one part; `the.train.scratch(recipe, dataset=..., held_out=...)` runs a
  recipe outside the catalogue, marked scratch.
- In a notebook, a `Run`, a `Plan` and a `Scorecard` draw the dashboard's own score bars, with the same refusals.

## The store

`the.Store()` opens the same store the command line does, and `verify_many` checks many artifacts at once.
[How it fits together](../../docs/architecture.md) explains the store; the calls are in the `.pyi` stubs.

## Datasets, the engine and ZuCo

| You want to                     | Call                                                                                       | Read more                                                 |
| ------------------------------- | ------------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| read a built dataset back       | `the.ir.dataset(store, id)`; a `Recording` gives every table as a read-only NPY view       | [From Python](../../docs/data.md#from-python)             |
| fetch, build, verify, probe     | `the.ingest.fetch`, `build`, `verify`, `source`, `probe`; Ctrl-C stops all of them cleanly | [The ingest engine](../../docs/data.md#the-ingest-engine) |
| the ZuCo corpora's native parse | `the.data.zuco1` and `zuco2`: the native L2 artifacts, memory-mapped                       | [ZuCo](../../docs/data.md#zuco)                           |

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

## Devices

One build serves every machine of its operating system. macOS builds Metal, and Linux and Windows build CUDA and
Vulkan; each loads its driver when first used. `device='auto'` takes the first one that finds a device and falls back
to Flex, the CPU backend, so a machine with no GPU still works. `the.compute.BUILT` lists what the build holds, and
`uv run python examples/host/devices.py` shows what this machine can open.

> [!NOTE]
> ROCm is the one opt-in: `maturin develop --release --features rocm`.

## Examples

The scripts in [`examples/`](examples/) each show one thing, in one folder per area:

| Folder        | Shows                                                                                |
| ------------- | ------------------------------------------------------------------------------------ |
| `host/`       | the devices this build can open                                                      |
| `store/`      | puts, hits, pins, errors and a remote tier                                           |
| `data/`       | building a dataset, reading THE-IR, one sentence's EEG, a MAT file, parity           |
| `evaluation/` | a frame and batches for a fold; scoring embeddings with their basis                  |
| `training/`   | a scratch run, swapping a part, cost, weight formats, text targets, obtaining models |
| `runs/`       | following, awaiting and reading a run; TensorBoard; the dashboard                    |

Run one from `bindings/python` as `uv run python examples/<folder>/<name>.py`; each takes `--help`.
`tests/package/test_examples.py` runs them all. [`examples/README.md`](examples/README.md) lists what each shows,
with the real-data commands.

## For contributors

<details>
<summary><b>Layout</b></summary>

```text
src/                         the PyO3 extension `thought_embeddings._native`
  lib.rs                     module and submodules: store, ingest, ir, view, verdict, compute, models, text, nn,
                             weights, train, runs, dash, zuco
  store/, ingest/, view/, verdict/, compute/, models/, text/, nn/, weights/, train/, runs/, dash/,
  {ir,zuco,logging,root}.rs  what each exports
  convert.rs, records.rs     Rust -> Python values
  cancel.rs                  long jobs on a worker thread, stopped by Ctrl-C
  error.rs                   the shape every exception class shares
python/thought_embeddings/   the package: one folder per module above
  _native/*.pyi              generated stubs, never edited by hand
python/the/                  `import the`: alias shim + typing shells
examples/<area>/              the scripts above, one folder per area
tests/<area>/                pytest, one folder per area: package, runtime, store, data, view,
                             verdict, models, runs; `conftest.py` beside them holds the shared fixtures
tests/fixtures/zuco/         a two-file synthetic corpus
tests/fixtures/zuco-parity/  the independent reader's digests of it
tools/stub-gen               writes the stubs
```

</details>

<details>
<summary><b>Stubs</b>: generated, never edited by hand</summary>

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

</details>

<details>
<summary><b>Rules that tests enforce</b></summary>

- A new native export is re-exported by its subpackage (`tests/package/test_package.py`).
- A new module of the package gets a typing shell under `python/the` (`tests/package/test_alias.py`).
- A closed set of names is a Rust enum with `#[derive(Closed)]`, listed once in `choices!` (`src/choice.rs`) and
  exported as its module's alias (`const Policy: Alias<Policy>`). A call takes or returns `Choice<Policy>`, and the
  stubs say `type Policy = Literal[...]` once and `policy: Policy` everywhere (`tests/package/test_package.py` checks
  `CHOICES`). A defaulted argument keeps its default in the stubs by naming the alias as text: `policy: "Policy" =
  "all"`, or `"ir.EventKind"` for another module's.
- Any other type PyO3 cannot infer goes in the signature as text: `-> "list[tuple[int, int]]"`.
- Docstrings are Google style. Every `>>>` example runs against the fixture corpus (`tests/package/test_docstrings.py`),
  except the few marked `# doctest: +SKIP` that need real data or the network.

</details>
