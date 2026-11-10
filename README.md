# thought-embeddings

Subject-invariant **thought embeddings** learned from brain recordings aligned to text, scored against brain-free
floors, and decoded to text by a frozen language model.

One Rust core, three faces:

| Face   | Name                                                  |
| ------ | ----------------------------------------------------- |
| Rust   | `the` (facade crate re-exporting every `the-*` crate) |
| Python | `thought_embeddings`, also importable as `the`        |
| CLI    | `the`                                                 |

It is a ground-up redesign of the frozen Python [`zte`](https://github.com/victor-iyi/zte) (ZuCo only), which stays
the reference behind the published results.

## What a thought embedding must be

| #   | Property                       | Tested by                                       |
| --- | ------------------------------ | ----------------------------------------------- |
| 1   | Subject invariance             | leave one subject out (LOSO)                    |
| 2   | Compositionality               | word -> sentence structure in the embedding     |
| 3   | Device and montage agnosticism | train on one cap or dataset, score on another   |
| 4   | Decodability                   | text generated from the embedding               |
| 5   | Falsifiability                 | must beat brain-free floors (length, gaze, ...) |

## How it works

Each dataset is lowered **once**, by its own adapter, into **THE-IR**. Everything downstream reads only THE-IR, so an
experiment written once runs on every dataset that has the capabilities it needs.

```mermaid
flowchart LR
  src["source files<br/>res/data/&lt;id&gt;"] --> adapter["adapter<br/>the-data/src/&lt;id&gt;"]
  adapter --> l2["native parse (L2)<br/>lossless"]
  l2 --> ir[("THE-IR<br/>streams · spans · events<br/>extents · features · texts")]
  ir --> views["the-view<br/>epochs · splits · batches"]
  views --> train["the-train<br/>the-nn"]
  train --> verdict["the-verdict<br/>metric + basis + floor"]
  train --> telepath["the-telepath<br/>decoder"]
  store[["the-store: every box above is a cached artifact"]] -.- l2
  store -.- ir
```

An experiment states what it needs, and a dataset is checked against that before anything runs:

```text
experiment.requires = ["subjects.multi", "neural.word_onset|neural.fixation"]
dataset.capabilities ⊇ requires  ->  run       otherwise  ->  refused, with what is missing
```

A text is identified by its content, `id = hash(level, text)`, so the same sentence read by 12 subjects, or in two
datasets, is one id: the cross-subject positive is a join, not a guess.

## Status

<!-- crates:begin -->

| Crate          | Phase | Built | Summary                                                                                                       |
| -------------- | ----- | ----- | ------------------------------------------------------------------------------------------------------------- |
| `the-store`    | 0     | yes   | Content-addressed artifacts, verified reads, tiers, pins, GC, NPY columns, per-crate closures                 |
| `the-ir`       | 1     | yes   | Dataset-agnostic IR: streams, spans, events, extents, features, texts by content id, capabilities             |
| `the-adapter`  | 1     | yes   | The adapter contract (Adapter, Native, Parity, Source) and shared format readers (MAT v5, MAT v7.3)           |
| `the-ingest`   | 1     | yes   | Dataset-agnostic engine: fetch (resumable, checksummed), single-read parse, lower, index, parity              |
| `the-data`     | 1     | yes   | Dataset adapters, one submodule per dataset (ZuCo 1.0, ZuCo 2.0), and the dataset registry                    |
| `the-view`     | 2     | no    | Views over THE-IR for any dataset: epochs, segment policies, masks, splits, fitted transforms, packed batches |
| `the-verdict`  | 2     | no    | Evaluation: metrics that carry their basis, brain-free floors and statistics                                  |
| `the-kernels`  | 3     | no    | Custom CubeCL kernels, written only where a profile shows stock operations dominate                           |
| `the-nn`       | 3     | no    | Model definitions on Burn: the thought encoder, Qwen2.5 and Telepath's bridge                                 |
| `the-train`    | 4     | no    | Training: the stratified sampler, runs keyed by recipe and the fold x seed x arm matrix                       |
| `the-telepath` | 6     | no    | Telepath, the decoder: frozen Qwen2.5 steered by a trained bridge, gated by eight controls                    |
| `the-lens`     | 7     | no    | Lens: saliency, attention and latency read-outs for one reading                                               |

<!-- crates:end -->

Also: `the` (Rust facade), `the-cli` (the binary), `the-py` (Python package, `bindings/python`). The TPU engine
(phase 8) is deferred. `the bench` prints this table from the code, and `crates/the/tests/docs_crates.rs` keeps the
copy here equal to it.

## Quick start

Needs [rustup](https://rustup.rs) (the pinned toolchain installs itself) and, for Python,
[uv](https://docs.astral.sh/uv/).

```sh
cargo build --release
alias the=./target/release/the

the datasets                                # the registry, and what this store has built
the ingest build --dataset zuco1 --fetch    # download, parse, lower to THE-IR, index, pin
the ingest verify --dataset zuco1           # native parse vs an independent reader's digests
```

```python
import the

zuco = the.ir.dataset(the.Store(), 'zuco1')  # None until it is built
for event, samples in zuco.recording(0).epochs('fixation', 'eeg'):
    ...                                      # (samples, channels) float32 views, no copy
```

**[docs/USAGE.md](docs/USAGE.md)** has the rest: debug and release builds, fetching and verifying each dataset, the
store, the Python API, the examples, tests, and logging.

## Datasets

Two are implemented, ZuCo 1.0 (`zuco1`) and ZuCo 2.0 (`zuco2`), both EEG with eye tracking; their table is in
[`datasets/README.md`](datasets/README.md). Records live in [`datasets/registry.toml`](datasets/registry.toml); how to
add one is in
[`datasets/README.md`](datasets/README.md) and, step by step, [docs/adding-a-dataset.md](docs/adding-a-dataset.md).
The two corpora are compared in [docs/datasets/zuco.md](docs/datasets/zuco.md).

## The store

Every expensive result is an artifact named by what produced it: its key is a BLAKE3 hash of the producer (name,
version, the `Cargo.lock` closure its crate reaches), its canonical params and its inputs' keys
([docs/store.md](docs/store.md#the-key) has the formula, field by field).

```mermaid
flowchart LR
  ask["get_or_create(recipe)"] --> local{"in res/store?"}
  local -- yes --> hit["hit"]
  local -- no --> remote{"in remote tier?"}
  remote -- yes --> fetched["fetched"]
  remote -- no --> run["run producer<br/>(one per key at a time)"] --> created["created"]
```

- Files are verified against their manifest on first read, then trusted while size, mtime, ctime and inode hold.
- THE-IR adopts a native sample column already in `f32` (ZuCo 1.0's) as a copy-on-write clone, so lowering it costs
  almost no disk; a `double` column (ZuCo 2.0's) is rounded into new `f32` files.
- The remote tier (`--remote <dir>` or `THE_STORE_REMOTE`, e.g. a mounted Drive folder) survives ephemeral machines.

```sh
the store ls | verify [KEY] [--force] | pin NAME KEY | unpin NAME | pins | gc [--apply] | push
```

## `res/`: everything read or made

```text
res/                 git-ignored
├── data/<id>/       source files, read only        $THE_DATA overrides the parent folder
├── parity/<id>/     independent reader's digests   $THE_PARITY
└── store/           every artifact                 $THE_STORE
```

Each folder also has a command-line flag, which wins over the variable.

## Experiments

[`experiments/catalog.toml`](experiments/catalog.toml) holds dataset-agnostic recipes, their scoring protocols and the
datasets they run on. It is **empty for now**; its header documents the format. Its presence also marks the workspace
root.

## The Python baseline

A speed or memory claim against the original system is a ratio against the Python `zte`, measured on the same machine
([docs/performance.md](docs/performance.md) compares Rust builds before and after a change instead):

```sh
uv run --project ../zte python tools/baseline/profile_python.py --probe all --mat <results*.mat>
# -> res/baseline/python-all-<system>-<arch>.json unless --out
```

The Python `zte` repository is found by `--zte-root`, else `THE_ZTE_ROOT`, else `../zte`.

## Examples

Every runnable example, Rust and Python, with its purpose, whether it needs real data, and its command, is listed in
**[docs/examples.md](docs/examples.md)**. Three to start with, none needing data:

```sh
cargo run -p the --example pipeline               # the whole pipeline through the facade, stage by stage
cargo run -p the-ingest --example csv_dataset     # the smallest complete adapter
cargo run -p the-data --example zuco_walkthrough  # a synthetic ZuCo file through the engine
```

## Documentation

**[docs/README.md](docs/README.md)** is the index: architecture, the store, THE-IR, the ingest engine, the MAT
formats, the ZuCo corpora and their L2 layout, adding a dataset, the Python package, performance and the examples.
Each page cites the code behind what it says.

## Development

```sh
scripts/check.sh               # everything CI runs; details in docs/USAGE.md
```

## Licence

MIT.
