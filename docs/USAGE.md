# Using thought-embeddings

How to build, get data in, use it from Python, and test. Each phase adds its commands here as it lands; today that
means the store (phase 0) and ingestion into THE-IR (phase 1).

- [Build](#build)
- [Data: fetch, build, verify](#data-fetch-build-verify)
- [The store](#the-store)
- [Python](#python)
- [Examples](#examples)
- [Tests and checks](#tests-and-checks)
- [Logging and debugging](#logging-and-debugging)

## Build

Needs [rustup](https://rustup.rs) (the toolchain pinned in `rust-toolchain.toml` installs itself on first use) and, for
Python, [uv](https://docs.astral.sh/uv/).

```sh
cargo build                      # debug: quick to compile, slow to run; target/debug/the
cargo build --release            # release (thin LTO): use it for real data; target/release/the
cargo build --release -p the-cli # only the binary
```

`cargo run` builds and runs in one step. Anything after `--` goes to the binary:

```sh
cargo run -p the-cli -- --help              # debug
cargo run --release -p the-cli -- datasets  # release
```

Parsing a dataset's tens of gigabytes takes minutes in a release build and much longer in a debug build, so use `--release` for
real data and debug builds for tests and small fixtures. The examples below write `the` for
`./target/release/the`:

```sh
alias the=./target/release/the
```

## Data: fetch, build, verify

Each dataset is one id (`the datasets` lists them all). Implemented today: `zuco1` (ZuCo 1.0, 63.8 GB as
zips) and `zuco2` (ZuCo 2.0, 67.3 GB for its 36 results files); sizes from `datasets/registry.toml`.

```mermaid
flowchart LR
  fetch["the ingest fetch"] --> data["res/data/&lt;id&gt;"]
  data --> build["the ingest build"] --> store[("res/store<br/>L2 + THE-IR, pinned")]
  parity["tools/parity"] --> digests["res/parity/&lt;id&gt;"]
  store --> verify["the ingest verify"]
  digests --> verify
```

```sh
the ingest fetch  --dataset zuco2          # download into res/data/zuco2: parallel, resumable, checksummed
the ingest build  --dataset zuco2          # parse (L2), lower to THE-IR, index, pin
the ingest build  --dataset zuco2 --fetch  # both in one step
the ingest status --dataset zuco2          # per file: sources, native artifact, parity
```

`--dataset` defaults to `zuco1`. If the files are already on disk, point `--source DIR` (or `$THE_DATA`, the parent
folder of every dataset) at them. A rebuild on unchanged sources only hits the store. Ctrl-C stops cleanly, and the
next run parses only what is left. `--jobs N` caps how many files are parsed at once. It defaults to the number of
cores, or fewer on a machine with little memory.

**Verify** compares the native parse with an independent reader: scipy for MAT v5 (ZuCo 1.0), h5py for v7.3
(ZuCo 2.0). Write the reference digests once, then check:

```sh
uv run --project tools/parity python -m parity res/data/zuco2/'Matlab files'/*.mat --dataset zuco2  # -> res/parity/zuco2
the ingest verify --dataset zuco2                                                                  # every file must pass
```

The digest step reads files one at a time. Its `--out` defaults to `res/parity/<id>`, and it resumes where it stopped.

**Inspect** a file without building it:

```sh
the ingest probe <file.mat>   # every field path with its classes, storage types, dims and counts
```

Where things go: everything lives under the workspace's `res/` (`data/`, `parity/`, `store/`). Set `$THE_DATA`,
`$THE_PARITY` or `$THE_STORE` to an absolute path to move a folder; the matching flag (`--source`, `--parity`,
`--store`) overrides the variable.

A `.env` file at the repository root (git-ignored) supplies the `THE_*` variables the shell leaves unset or empty, and
no others, to the `the` binary (which reads them in place) and to `import the` (which copies them into `os.environ`);
both stop on a malformed file, the shell's own value always wins, and a non-empty `THE_NO_DOTENV` turns the file off.
Any other line only feeds a later `${NAME}`, so set a dependency's variable (`NO_COLOR`, `RAYON_NUM_THREADS`) in the
shell. Rust examples and library callers read only the process environment, so export the variable they need
(`export THE_DATA=...`) before `cargo run --example`. To keep a large corpus on another disk:

```sh
# .env
THE_DATA="/Volumes/External/thought-embeddings/data"   # holds zuco1/, zuco2/, ...
```

## The store

```sh
the store status                 # artifacts, bytes, pins, staging, quarantine, remote tier
the store ls                     # every artifact: kind, size, key
the store verify [KEY] [--force] # re-hash against the manifest (all artifacts without a KEY)
the store pins                   # named roots; `the store pin NAME KEY` / `the store unpin NAME`
the store gc                     # report what no pin reaches; `--apply` deletes it
the store push --remote DIR      # copy local artifacts the remote tier lacks
```

Any command takes `--json` for machine-readable output. `the bench` measures this machine and prints where every crate
stands.

## Python

```sh
cd bindings/python
uv sync                       # builds the Rust extension (maturin) and installs the package, Python 3.14+
uv run python                 # a shell with `import the` available
```

`uv sync` rebuilds the extension whenever a Rust source changes. If you move or copy the repository, recreate the venv
there (`uv venv --clear && uv sync`), because a venv is not relocatable: its activate script would still set
`VIRTUAL_ENV` to the old folder, and uv warns that it does not match `.venv`.

```python
import the

store = the.Store()                               # res/store, or $THE_STORE
zuco = the.ingest.build(store, 'zuco2', fetch=True)  # same as `the ingest build --dataset zuco2 --fetch`
print(sorted(zuco.capabilities))

zuco = the.ir.dataset(store, 'zuco2')             # read a built dataset back; None if not built
recording = zuco.recording(0)
for event, samples in recording.epochs('fixation', 'eeg'):
    ...                                           # (samples, channels) float32, memory-mapped, no copy (one
                                                  # event stored in two places is joined: a copy)
```

The command line's `ingest` commands also exist in Python: `the.ingest.fetch`, `verify`, `source` and `probe`. The
modules are described in [python.md](python.md) and [`bindings/python`](../bindings/python/README.md), and the
scripts in its [`examples`](../bindings/python/examples/README.md).

## Examples

Every example, Rust and Python, with its purpose, the data it needs and its command, is in
[examples.md](examples.md); each file's header also says how to run it. These need no data:

```sh
cargo run -p the            --example pipeline          # the whole pipeline through the facade, stage by stage
cargo run -p the-store      --example walkthrough       # produce once, hit, corruption, pins, gc
cargo run -p the-ir         --example lower_and_read    # two subjects, one sentence, the cross-subject positive
cargo run -p the-ingest     --example csv_dataset       # the smallest adapter, end to end
cargo run -p the-data       --example zuco_walkthrough  # a synthetic ZuCo file through the engine (--dataset zuco2 too)
cargo run -p the-data       --example zuco1_l2          # the committed fixture's L2: tables, value tree, digest
cargo run -p the-data       --example zuco_parity       # the committed fixture against its scipy digest
```

These take real data or a built store:

```sh
cargo run --release -p the-data    --example ir_matches_l2 -- zuco2      # THE-IR equals the parse, bit for bit
cargo run --release -p the-data    --example zuco_parity -- --dataset zuco2 --file resultsYAC_NR.mat
cargo run --release -p the-adapter --example mat_stream -- <file.mat>  # MAT read throughput
```

Python examples: `cd bindings/python && uv run python examples/read_ir.py --help`.

## Tests and checks

```sh
scripts/check.sh               # everything CI runs: fmt, clippy -D warnings, tests, docs, Python, ruff, pyright
scripts/check.sh --rust-only   # the Rust half
```

Smaller loops:

```sh
cargo test -p the-ingest                       # one crate (unit, integration and doc tests)
cargo test -p the-ingest jobs::tests           # tests whose name matches
cargo test --release -p the-data -- --ignored  # tests on the real ZuCo 1.0 files in res/ (skipped by default)
cargo clippy --workspace --all-targets -- -D warnings
cargo doc --workspace --no-deps --open

cd bindings/python && uv run python -m pytest -q        # the Python package
cd tools/parity    && uv run python -m pytest -q        # the independent reader
```

Tests use synthetic fixtures and never touch the network: the Python suite sends every request through a local
proxy that refuses it.

## Logging and debugging

```sh
the -v  ingest build      # debug logs; -vv for trace; -q for warnings only
THE_LOG=the_ingest=trace the ingest build      # filter directives, overriding -v
the ingest build --log-json res/logs/build.jsonl --trace-chrome res/logs/build.json  # open the trace in Perfetto
RUST_BACKTRACE=1 cargo run -p the-cli -- ingest status
```

In Python, `the.init_logging()` sends the same events to the `logging` module.
