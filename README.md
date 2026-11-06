# zte-rs

Thought embeddings from EEG, built natively in Rust: a ground-up redesign of the Python
[`zte`](https://github.com/victor-iyi/zte) research system on the ZuCo corpus, with a Rust API, a Python API
(`zte`) and one command-line tool (`zte-rs`).

zte-rs is not a port. It keeps what the Python system validated, fixes what its measurements showed was wrong,
reads the 63.80 GB corpus once into a content-addressed store, and judges every result against brain-free floors
by construction. The full design and plan live in the design document:
[zte-rs: Design and Implementation Plan](https://claude.ai/artifact/7r3fYwsRMVo2tg4ZF4EJBm).

## Status

**Phase 0 (foundations) is built:** the Cargo workspace, the content-addressed store (`zte-store`), the
`zte-rs` binary with its nine subcommands wired, the Python package, the benchmark harness and the Python
baseline profiler. Every other crate exists, is wired into the CLI and the Python package, and reports the phase
that builds it:

| Crate         | Phase     | What it is for                                                                       |
| ------------- | --------- | ------------------------------------------------------------------------------------ |
| `zte-store`   | 0 (built) | Content-addressed artifacts, verified reads, local and remote tiers, pins and GC     |
| `zte-ingest`  | 1         | Ranged fetch of the ZuCo zips and a streaming MAT v5 parser into the canonical store |
| `zte-data`    | 2         | Views: epochs, masks, splits, fits and packed batches                                |
| `zte-verdict` | 2         | Metrics that carry their basis, brain-free floors and statistics                     |
| `zte-kernels` | 3         | Custom CubeCL kernels, only where a profile shows stock operations dominate          |
| `zte-nn`      | 3         | Models on Burn: the thought encoder, Qwen2.5 and Scribe's bridge                     |
| `zte-train`   | 4         | The stratified sampler, runs keyed by recipe, the fold x seed x arm matrix           |
| `zte-scribe`  | 6         | Scribe, the decoder, gated by eight controls                                         |
| `zte-lens`    | 7         | Saliency, attention and latency read-outs                                            |
| `zte`         |           | The Rust API in one dependency: re-exports every crate and lists where each stands   |
| `zte-cli`     |           | The `zte-rs` binary                                                                  |
| `zte-py`      |           | The `zte` Python package (maturin), in `bindings/python`                             |

The TPU engine (phase 8) is deferred.

## Quick start

Requirements: [rustup](https://rustup.rs) (the pinned toolchain in `rust-toolchain.toml` installs itself) and,
for the Python package, [uv](https://docs.astral.sh/uv/).

```sh
cargo build --release
./target/release/zte-rs --help
./target/release/zte-rs bench            # measure this machine; shows every crate's phase
./target/release/zte-rs store status     # res/store at the checkout root, from any folder (or --store, ZTE_STORE)
./target/release/zte-rs ingest parse     # res/data/zuco -> res/store (or --corpus, ZTE_CORPUS)
./target/release/zte-rs ingest verify    # against tools/parity's digests in res/parity (or --parity, ZTE_PARITY)
uv run --project tools/parity python -m parity res/data/zuco/'Matlab files'/results*.mat  # writes res/parity

scripts/check.sh                         # everything CI runs: fmt, clippy, tests, docs, Python package
```

The Python package:

```sh
cd bindings/python
uv sync                                  # builds the Rust extension with maturin
uv run python -c "import zte; print(zte.crates())"
uv run python -m pytest
```

## Data and artifacts: `res/`

Everything zte-rs reads or makes lives in the checkout's `res/` folder, which git ignores:

```text
res/data/zuco    the ZuCo 1.0 extract (`Matlab files/results<SUBJECT>_<TASK>.mat`), read only
res/parity       tools/parity's reference digests, one `<stem>.json` and `<stem>.source.json` per file
res/store        the content-addressed store: every artifact, from L2 columns to runs
```

Each has an environment variable that overrides it with an absolute path (`ZTE_CORPUS`, `ZTE_PARITY`, `ZTE_STORE`), and
a command-line flag that overrides that.

## The store

Every expensive result is an artifact keyed by a BLAKE3 hash of what produced it: its kind, its inputs' keys, its
canonical parameters and its producer (including the locked dependency set). A job asks the store first and runs
only on a miss; one producer per key runs at a time; files are verified against their manifest on first read and
then trusted only while their size and modification time are unchanged. A remote tier (`--remote <dir>` or
`ZTE_STORE_REMOTE`, for example a mounted Drive folder) keeps a persistent copy for ephemeral machines.

```sh
zte-rs store ls | verify [KEY] [--force] | pin NAME KEY | unpin NAME | pins | gc [--apply] | push
```

## The Python baseline

`tools/baseline/profile_python.py` profiles the Python `zte` (the `.mat` loader and the flagship frontend's
training step) on the machine it runs on. Every zte-rs speed or memory claim is a ratio against it, on the same
machine:

```sh
uv run --project ../zte python tools/baseline/profile_python.py --probe all --mat <results*.mat> \
  --out res/baseline/python_<machine>.json
```

It finds the Python repository from `--zte-root`, else `ZTE_PYTHON_ROOT`, else a `zte` directory beside this checkout.

## Experiments

`experiments/catalog.toml` lists 18 entries, named after BCI and EEG researchers (`berger`, `vidal`, `lawhern`,
`schirrmeister`, `birbaumer`, `wolpaw`, `kutas`, `blankertz`, `nicolelis`, `gratton`). Thirteen are built on the 15
Python configs carried forward (of 81); `kutas`, `blankertz-ema`, `nicolelis-ensemble` and `gratton` are new, and
`wolpaw-anchors` is a study rather than a config. The catalogue lists each of the other 66 configs under the reason it
is skipped.

## Licence

MIT.
