# thought-embeddings

**Thought embeddings** are vectors learned from brain recordings of people reading text. This project learns them so
that they do not depend on who was recorded. It scores them against baselines that use no brain data. It then turns
them back into text with a frozen language model.

New here? The [glossary](docs/glossary.md) explains every special word, and [documentation index](docs/README.md) lists
every page.

## One core, three ways to use it

The system is written once, in Rust. You can reach it in three ways:

| You want to       | Rust (`the` crate)            | Python (`import the`)              | Command line                       |
| ----------------- | ----------------------------- | ---------------------------------- | ---------------------------------- |
| build a dataset   | `the::ingest::build`          | `the.ingest.build(store, 'zuco1')` | `the ingest build --dataset zuco1` |
| read it back      | `the::ingest::pinned_dataset` | `the.ir.dataset(store, 'zuco1')`   | `the ingest status`                |
| list the pins     | `the::store::Store::pins`     | `store.pins()`                     | `the store pins`                   |
| see what is built | `the::CRATES`                 | `the.crates()`                     | `the bench --quick`                |
| pack a batch      | `the::view::Frame::pack`      | `frame.pack(rows, fit)`            | none: a model asks for it          |

The Python package is `thought_embeddings`; `import the` is the same package under a short name.

This is a new design, not a port. The earlier Python system, [`zte`](https://github.com/victor-iyi/zte), handles one
dataset (ZuCo). It stays frozen as the reference behind the published results.

## What a thought embedding must be

| #   | Property                       | Tested by                                       |
| --- | ------------------------------ | ----------------------------------------------- |
| 1   | Subject invariance             | leave one subject out (LOSO)                    |
| 2   | Compositionality               | word -> sentence structure in the embedding     |
| 3   | Device and montage agnosticism | train on one cap or dataset, score on another   |
| 4   | Decodability                   | text generated from the embedding               |
| 5   | Falsifiability                 | must beat brain-free floors (length, gaze, ...) |

## How it works

Each dataset has its own file format. An [adapter](docs/glossary.md#adapter) reads that format **once** and writes
the data in one common form, **THE-IR**. Everything after the adapter reads only THE-IR. So an experiment written
once runs on any dataset that has what it needs.

```mermaid
flowchart LR
  src["source files<br/>res/data/&lt;id&gt;"] --> adapter["adapter<br/>one per dataset"]
  adapter --> l2["native parse<br/>lossless"]
  l2 --> ir[("THE-IR<br/>streams · spans · events<br/>extents · features · texts")]
  ir --> views["the-view<br/>epochs · masks · splits · batches"]
  views --> verdict["the-verdict<br/>metric + basis + floor"]
  views --> train["the-train<br/>the-nn"]
  train --> verdict
  train --> telepath["the-telepath<br/>decoder"]
  store[["the-store: every box above is a stored artifact"]] -.- l2
  store -.- ir
  store -.- views

  classDef planned stroke-dasharray: 4 3
  class train,telepath planned
```

Solid boxes work today. Dashed boxes are planned.

Three ideas hold it together:

**1. A dataset says what it can give.** These are its [capabilities](docs/glossary.md#capability). An experiment
says what it needs. The two are compared before anything runs:

| An experiment needs                  | ZuCo 1.0 and 2.0       | Result                                    |
| ------------------------------------ | ---------------------- | ----------------------------------------- |
| `subjects.multi`                     | have it                | runs                                      |
| `neural.word_onset\|neural.fixation` | have `neural.fixation` | runs: either one is enough                |
| `neural.trial`                       | do not have it         | refused, with the name of what is missing |

The capabilities in this table are the ones `datasets/registry.toml` expects of the two datasets.

**2. A text is named by its content.** The id of a sentence is a hash of its level and its normalised text. The same
sentence read by 12 subjects, or found in two datasets, has one id. Finding two subjects who read the same sentence
is a join on that id, not a guess.

**3. Every costly result is stored once.** A result is an [artifact](docs/glossary.md#artifact) in the
[store](docs/glossary.md#store). Its name is a hash of what made it. Ask for it again and the store hands it back.

## Status

<!-- crates:begin -->

| Crate          | Phase | Built | Summary                                                                                                             |
| -------------- | ----- | ----- | ------------------------------------------------------------------------------------------------------------------- |
| `the-store`    | 0     | yes   | Content-addressed artifacts, verified reads, tiers, pins, GC, NPY columns, per-crate closures                       |
| `the-ir`       | 1     | yes   | Dataset-agnostic IR: streams, spans, events, extents, features, texts by content id, capabilities                   |
| `the-adapter`  | 1     | yes   | The adapter contract (Adapter, Native, Parity, Source) and shared format readers (MAT v5, MAT v7.3)                 |
| `the-ingest`   | 1     | yes   | Dataset-agnostic engine: fetch (resumable, checksummed), single-read parse, lower, index, parity                    |
| `the-data`     | 1     | yes   | Dataset adapters, one submodule per dataset (ZuCo 1.0, ZuCo 2.0), and the dataset registry                          |
| `the-view`     | 2     | yes   | Views over THE-IR for any dataset: epochs, segment policies, masks, splits, fitted transforms, packed batches       |
| `the-verdict`  | 2     | yes   | Evaluation: metrics that carry their basis, brain-free floors and statistics                                        |
| `the-compute`  | 3     | no    | Devices, backend settings, precision, counters and measurement: the one place that names a Burn backend             |
| `the-kernels`  | 3     | no    | Custom CubeCL kernels, written only where a profile shows stock operations dominate                                 |
| `the-formats`  | 3     | no    | Weight containers without a tensor library: safetensors, PyTorch state dicts, ONNX, burnpack headers, digests       |
| `the-hub`      | 3     | no    | The model registry, pinned Hub files as store artifacts, and the licence of each model                              |
| `the-nn`       | 3     | no    | Model definitions on Burn: the thought encoder, Qwen2.5 and Telepath's bridge                                       |
| `the-text`     | 3     | no    | Text targets: native BERT-family and static encoders, tokenisers and the text artifacts a run reads                 |
| `the-runs`     | 4     | no    | Runs on disk: events, journal, segments, control, listing, retention, upload, claims and plans                      |
| `the-train`    | 4     | no    | Training: the stratified sampler, runs keyed by recipe and the fold x seed x arm matrix                             |
| `the-dash`     | 4     | no    | The live dashboard: an HTTP server, its API, stream and control, embedded assets and device readings                |
| `the-telepath` | 6     | no    | Telepath, the decoder: frozen Qwen2.5 steered by a trained bridge, gated by eight controls                          |
| `the-lens`     | 7     | no    | Lens: saliency, attention and latency read-outs for one reading                                                     |

<!-- crates:end -->

A crate is marked built once its phase's [gate](docs/glossary.md#gate) has passed. Phase 2's gate passed:
`the-view` (epochs, masks, splits, frames, fitted transforms, resampling, band power, packed batches) and
`the-verdict` (scores with their basis, floors, statistics) match the Python reference on a real checkpoint.

Five more workspace members are not library crates: `the` (the Rust facade), `the-cli` (the binary), `the-bench`
(the benchmarks), `the-py` (the Python package, in `bindings/python`) and `the-testguard` (the test runner, in
`tools/testguard`). The TPU engine (phase 8) is deferred.

`the bench` prints this table from the code. The test `crates/the/tests/docs_crates.rs` keeps the copy here equal to
it.

## Quick start

You need [rustup](https://rustup.rs); the pinned toolchain installs itself. For Python you also need
[uv](https://docs.astral.sh/uv/).

```sh
cargo build --release
alias the=./target/release/the

the datasets                                # the datasets it knows, and which are built here
the ingest build --dataset zuco1 --fetch    # download, parse, lower to THE-IR, index, pin
the ingest verify --dataset zuco1           # compare our parse with an independent reader's digests
```

```python
import the

zuco = the.ir.dataset(the.Store(), 'zuco1')  # None until it is built
for event, samples in zuco.recording(0).epochs('fixation', 'eeg'):
    ...                                      # (samples, channels) float32; a view, no copy, if stored in one place
```

**[Usage](docs/guide/usage.md)** has every command: builds, data, the store, benchmarks, Python, tests, logging.

## The `the` binary

```sh
the datasets [--tier N] [--all]
the ingest probe FILE | fetch | build [--fetch] | status | verify
the store status | ls | verify [KEY] [--force] | pin NAME KEY | unpin NAME | pins | gc [--apply] | push
the bench [--suite NAME] [--quick] [--no-save] [FILTER ...]
the verdict score --embeddings FILE.npz | floors --dataset ID | parity --npz FILE.npz --expected FILE.json
the train plan | run | matrix | worker | resume
the runs ls | show | events | diff | summary | verify | pause | resume | stop | seal | export | pin | unpin | rm | prune
the dash [--bind ADDR] [--port P] [--no-control] | snapshot (--run RUN... | --plan PLAN) --out FILE
the devices | models | parts | embed | weights
```

- `KEY` may be the first 4 or more characters of a key.
- `--json` makes any command print JSON. `--store DIR` and `--remote DIR` choose the store and its remote tier.
- Ctrl-C stops a run at its next safe point. What it finished stays in the store, and a rerun does only the rest. A
  training run publishes a state first, and the same command continues it.
- `transfer`, `decode` and `lens` name later phases. They exit with status 2.

## Datasets

Two are implemented: ZuCo 1.0 (`zuco1`) and ZuCo 2.0 (`zuco2`). Both are EEG with eye tracking.

- The list of datasets: [`datasets/README.md`](datasets/README.md) and
  [`datasets/registry.toml`](datasets/registry.toml).
- How to add one, step by step: [Adding a dataset](docs/datasets/adding-a-dataset.md).
- The two ZuCo datasets in detail: [docs/datasets/](docs/datasets/).

## The store

```mermaid
flowchart LR
  ask["get_or_create(recipe)"] --> local{"in res/store?"}
  local -- yes --> hit["hit"]
  local -- no --> remote{"in remote tier?"}
  remote -- yes --> fetched["fetched"]
  remote -- no --> run["run producer<br/>(one per key at a time)"] --> created["created"]
```

A result's [key](docs/glossary.md#key) is a hash of the code that made it, its settings and its inputs. The store
looks the key up before doing any work. [The store](docs/store/README.md) explains it.

## Where files go

```text
res/                 git-ignored
├── data/<id>/       source files, read only        $THE_DATA overrides the parent folder
├── parity/<id>/     independent reader's digests   $THE_PARITY
└── store/           every artifact                 $THE_STORE
```

Each folder also has a command-line flag, which wins over the variable. A `.env` file at the workspace root can set
the variables. [Configuration](docs/guide/configuration.md) has the rules.

## Benchmarks

```sh
cargo bench -p the-bench                 # every suite: time, throughput, heap, compared with the previous run
cargo bench -p the-bench --bench store   # one suite, by its name
the bench --quick                        # a smoke run from the binary: every benchmark once, nothing saved
```

[Performance](docs/design/performance.md) says how to read the table.
[Speed and memory](docs/design/speed-and-memory.md) says what the design does to be fast.

[Benchmarks](docs/guide/benchmarks.md) has every suite, the device they run on, and how to measure the Python `zte`.

## Experiments

[`experiments/catalog.toml`](experiments/catalog.toml) holds the experiments: recipes that name no dataset, the way each
is scored, and the datasets it runs on. Only what it lists is run. Its header describes the format, and the file also
marks the workspace root. [Training](docs/training/README.md) says how a plan and a run are made from it.

## Examples

**[Examples](docs/guide/examples.md)** lists every example, Rust and Python. Almost all run with no data and no
arguments. Six to start with:

```sh
cargo run -p the --example pipeline               # the whole system on a made-up dataset, stage by stage
cargo run -p the-ingest --example csv_dataset     # the smallest complete adapter
cargo run -p the-view --example fold_to_samples   # from a dataset to the samples a fold trains on
cargo run -p the-view --example train_batches     # a frame, a fitted transform and packed batches for a model
cargo run -p the-data --example zuco_walkthrough  # a made-up ZuCo file through the engine
cargo run -p the-train --features testing --example scratch_run   # one run, trained and scored on synthetic data
```

To try training with no data and no download, [First run](docs/guide/first-run.md) walks through a demo workspace:
plan, train, pause, resume and export a run.

## Documentation

**[documentation index](docs/README.md)** is the index. Start with the [glossary](docs/glossary.md) if a word is new.

## Development

```sh
scripts/check.sh               # everything CI runs; details in docs/guide/usage.md
```

## Licence

MIT.
