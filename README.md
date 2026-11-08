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
the reference behind the dissertation's numbers. Design and plan:
[thought-embeddings: Design and Implementation Plan](https://claude.ai/artifact/7r3fYwsRMVo2tg4ZF4EJBm).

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
  ir --> views["views<br/>epochs · splits · batches"]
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

| Crate          | Phase | Built | Purpose                                                              |
|----------------|-------|-------|----------------------------------------------------------------------|
| `the-store`    | 0     | ✅    | Content-addressed artifacts, verified reads, remote tier, pins, GC   |
| `the-adapter`  | 1     | ✅    | The contract a dataset implements; shared readers (MAT v5)           |
| `the-ingest`   | 1     | ✅    | Fetch, read each byte once, parse, lower, index, verify              |
| `the-ir`       | 1     | ⏳    | THE-IR: writer, checked reader, capabilities                         |
| `the-data`     | 2     | ⏳    | One adapter per dataset (`zuco1`), the registry, views               |
| `the-verdict`  | 2     | ⏳    | Metrics with their basis, brain-free floors, statistics              |
| `the-kernels`  | 3     | ⏳    | Custom CubeCL kernels, only where a profile demands                  |
| `the-nn`       | 3     | ⏳    | Models on Burn: montage-agnostic encoder, Qwen2.5, Telepath's bridge |
| `the-train`    | 4     | ⏳    | Runs keyed by recipe; the fold x seed x arm x dataset matrix         |
| `the-telepath` | 6     | ⏳    | The decoder, gated by eight controls                                 |
| `the-lens`     | 7     | ⏳    | Saliency, attention and latency read-outs                            |

Also: `the` (Rust facade), `the-cli` (the binary), `the-py` (Python package, `bindings/python`). The TPU engine
(phase 8) is deferred. `the bench` prints this table from the code.

## Quick start

Needs [rustup](https://rustup.rs) (the toolchain in `rust-toolchain.toml` installs itself) and, for Python,
[uv](https://docs.astral.sh/uv/).

```sh
cargo build --release
alias the=./target/release/the

the datasets                        # the registry, and what this store has built
the ingest build --dataset zuco1 --fetch   # download, parse, lower to THE-IR, index, pin
the ingest verify --dataset zuco1   # native parse vs an independent reader's digests
the ingest status                   # per unit: sources, native artifact, parity
the store status                    # artifacts, bytes, pins, remote tier
the bench                           # this machine + every crate's phase
```

A rerun of `build` on unchanged sources is all store hits.

```python
import the
from the import ir

zuco = ir.dataset(the.Store(), 'zuco1')     # None until `the ingest build` has run
print(sorted(zuco.capabilities))
for event, samples in zuco.recording(0).epochs('fixation', 'eeg'):
    ...                                     # (samples, channels) float32 views, no copy
```

More in [`bindings/python`](bindings/python/README.md).

## Datasets

| id      | Status      | Modality           | Subjects |
| ------- | ----------- | ------------------ | -------- |
| `zuco1` | implemented | EEG + eye tracking | 12       |
| `zuco2` | planned     | EEG + eye tracking | 18       |

Records live in [`datasets/registry.toml`](datasets/registry.toml); how to add one is in
[`datasets/README.md`](datasets/README.md).

## The store

Every expensive result is an artifact named by what produced it:

```text
key = BLAKE3( kind, input keys, canonical params, producer + locked dependencies )
```

```mermaid
flowchart LR
  ask["get_or_create(recipe)"] --> local{"in res/store?"}
  local -- yes --> hit["hit"]
  local -- no --> remote{"in remote tier?"}
  remote -- yes --> fetched["fetched"]
  remote -- no --> run["run producer<br/>(one per key at a time)"] --> created["created"]
```

- Files are verified against their manifest on first read, then trusted while size and mtime hold.
- THE-IR adopts native sample files as copy-on-write clones, so lowering costs almost no disk.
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
datasets they run on. It is **empty for now**; its header documents the format. Its presence also marks the checkout
root.

## The Python baseline

Every speed or memory claim is a ratio against the Python `zte`, measured on the same machine:

```sh
uv run --project ../zte python tools/baseline/profile_python.py --probe all \
  --mat <results*.mat> --out res/baseline/python_<machine>.json
```

The Python checkout is found by `--zte-root`, else `THE_ZTE_ROOT`, else `../zte`.

## Development

```sh
scripts/check.sh               # fmt, clippy -D warnings, tests, docs, Python package, ruff, pyright
scripts/check.sh --rust-only
```

Contributor rules are in [`CLAUDE.md`](CLAUDE.md).

## Licence

MIT.
