# thought-embeddings

**Thought embeddings** are vectors learned from brain recordings of people reading text. This project learns them so
that they do not depend on who was recorded. It scores them against baselines that use no brain data. It then turns
them back into text with a frozen language model.

New here? [docs/](docs/README.md) is seven short pages built around figures, and the [glossary](docs/glossary.md)
explains every special word.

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

![The system on one page: source files, ingest, THE-IR, views, training and Verdict over the store, coloured by the
docs page that explains each](docs/img/system-map.svg)

The dashed box is planned. [Status](#status) says which crates are marked built.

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
| `the-io`       | 0     | no    | The one async runtime, for sockets and timers                                                                       |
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

`the-view` (epochs, masks, splits, frames, fitted transforms, resampling, band power, packed batches) and
`the-verdict` (scores with their basis, floors, statistics) are marked built in phase 2. Their tests hold every metric
to brute-force computations on synthetic cases, on one thread and on many. Phase 2's pass condition waits for the
owner's confirmation, so its [gate](docs/glossary.md#gate) is not yet counted as passed.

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

**[Guide](docs/guide.md)** has the rest: a first run with no data, the commands, Python, benchmarks, tests.

## The `the` binary

```sh
the datasets [--tier N] [--all]
the ingest probe FILE | fetch | build [--fetch] | status | verify
the store status | ls | verify [KEY] [--force] | pin NAME KEY | unpin NAME | pins | gc [--apply] | push
the bench [--suite NAME] [--quick] [--no-save] [FILTER ...]
the verdict score --embeddings FILE.npz | floors --dataset ID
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
- How to add one, step by step: [Adding a dataset](docs/data.md#adding-a-dataset).
- The two ZuCo datasets side by side: [ZuCo](docs/data.md#zuco).

## Experiments

[`experiments/catalog.toml`](experiments/catalog.toml) holds the experiments: recipes that name no dataset, the way each
is scored, and the datasets it runs on. Only what it lists is run. Its header describes the format, and the file also
marks the workspace root. [Models, training and runs](docs/training.md) says how a plan and a run are made from it.

## Documentation

| Page | Read it to |
| --- | --- |
| [Guide](docs/guide.md) | run it: a first run with no data, the commands, where files go, Python, examples, tests |
| [Getting a dataset in](docs/data.md) | see how any dataset becomes THE-IR, and add one |
| [Views and Verdict](docs/evaluation.md) | cut a dataset into epochs, folds and batches, and score honestly |
| [Models, training and runs](docs/training.md) | follow a recipe from a model to a run on disk and the dashboard |
| [How it fits together](docs/architecture.md) | understand the store, keys and threads |
| [Notebooks](docs/notebooks.md) | open, write and read the Jupyter notebooks, locally or on Colab |
| [Glossary](docs/glossary.md) | look up a word |

## Development

```sh
scripts/check.sh               # everything CI runs; details in docs/guide.md
```

## Licence

MIT.
