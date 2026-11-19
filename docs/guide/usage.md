# Using thought-embeddings

The commands: how to build, and the `the` binary at a glance, with Python, examples and tests. New words are in the
[glossary](../glossary.md).

- [Build](#build)
- [The `the` binary at a glance](#the-the-binary-at-a-glance)
- [Python](#python)
- [Examples](#examples)
- [Tests and checks](#tests-and-checks)

More commands have their own pages:

- [Data and the store](data-and-store.md): fetch, build and verify a dataset; look after the store.
- [Benchmarks](benchmarks.md): the suites, from the binary and from Cargo.
- [Logging, debugging and stopping a run](logging.md): `THE_LOG`, the trace files and Ctrl-C.

## Build

You need [rustup](https://rustup.rs). The toolchain named in `rust-toolchain.toml` installs itself on first use. For
Python you also need [uv](https://docs.astral.sh/uv/).

```sh
cargo build                       # debug: quick to compile, slow to run; target/debug/the
cargo build --release             # release: use it for real data; target/release/the
cargo build --release -p the-cli  # only the binary
```

`cargo run` builds and runs in one step. Anything after `--` goes to the binary:

```sh
cargo run -p the-cli -- --help              # debug
cargo run --release -p the-cli -- datasets  # release
```

Use a release build for real data. A debug build is fine for tests and small files. The rest of this page writes
`the` for the release binary:

```sh
alias the=./target/release/the
```

## The `the` binary at a glance

| Command        | What it does                                                                               |
| -------------- | ------------------------------------------------------------------------------------------ |
| `the datasets` | lists the datasets the [registry](../glossary.md#registry) knows, and which are built here |
| `the ingest`   | `probe`, `fetch`, `build`, `status`, `verify`: gets a dataset into the store               |
| `the store`    | `status`, `ls`, `verify`, `pin`, `unpin`, `pins`, `gc`, `push`                             |
| `the bench`    | prints where every crate stands, then runs the benchmark suites                            |
| `the verdict`  | `score`, `floors`, `parity`: scores embeddings with their basis and floors ([Verdict](../verdict/README.md)) |
| `the devices`  | `ls`, `warm`: the devices this build can open, and the warm-up of one epoch's shapes       |
| `the models`   | `ls`, `show`, `pin`, `fetch`, `add`, `verify`, `parity`, `targets`, `pieces`: the text models of the registry |
| `the parts`    | `ls`, `show`: the [parts](../training/parts.md) a recipe is made of                         |
| `the train`    | `plan`, `run`, `matrix`, `worker`, `resume`: [training](../training/README.md)             |
| `the runs`     | `ls`, `show`, `events`, `diff`, `summary`, `verify`, `pause`, `resume`, `stop`, `seal`, `export`, `pin`, `unpin`, `rm`, `prune`: [runs](../runs/README.md) |
| `the embed`    | the embeddings of a finished run, for one role of its fold or all of them                  |
| `the weights`  | `formats`, `inspect`, `export`, `import`: weights as files                                 |
| `the dash`     | the [dashboard](../dashboard/README.md), and `the dash snapshot` for one HTML file         |

Three more commands name later phases: `transfer`, `decode`, `lens`. Each one says which phase brings it and exits
with status 2. [First run](first-run.md) uses `train` and `runs` in a demo workspace.

These flags work with every command, before or after it:

| Flag                  | Meaning                                                                    |
| --------------------- | -------------------------------------------------------------------------- |
| `--store DIR`         | the local store (default: `$THE_STORE`, else `res/store`)                  |
| `--remote DIR`        | a [remote tier](../glossary.md#tier-remote) (default: `$THE_STORE_REMOTE`) |
| `--json`              | print one JSON document instead of text                                    |
| `-v`, `-vv`, `-q`     | debug logs, trace logs, warnings only                                      |
| `--color WHEN`        | `auto`, `always` or `never`                                                |
| `--log-json PATH`     | also write log events to a file, one JSON object per line                  |
| `--trace-chrome PATH` | also write a trace to open in Perfetto or `chrome://tracing`               |

Exit statuses: 0 for success, 1 for a failure, 2 for a usage error or a command whose phase is not built, 3 for a run
stopped by a request (`the runs stop`), 130 for a run stopped by an interrupt. The definitions are in
`crates/the-cli/src/main.rs` (`Cli`, `Command`) and `crates/the-cli/src/host.rs`
(`INTERRUPTED`, `NOT_BUILT`). `the <command> --help` prints every option.

Where the folders are, and how `.env` works, is on its own page: [Configuration](configuration.md).

## Python

```sh
cd bindings/python
uv sync                       # builds the Rust extension and installs the package (Python 3.14)
uv run python                 # a shell with `import the`
```

`uv sync` builds the extension again when a Rust source changes. If you move or copy the repository, make the
environment again there (`uv venv --clear && uv sync`): a Python environment cannot be moved.

```python
import the

store = the.Store()                                  # res/store, or $THE_STORE
zuco = the.ingest.build(store, 'zuco2', fetch=True)  # same as `the ingest build --dataset zuco2 --fetch`
print(sorted(zuco.capabilities))

zuco = the.ir.dataset(store, 'zuco2')                # read a built dataset back; None if it is not built
recording = zuco.recording(0)
for event, samples in recording.epochs('fixation', 'eeg'):
    ...                                              # (samples, channels) float32: a view of the mapped file,
                                                     # no copy for an event stored in one place
```

`the.ingest` also has `fetch`, `verify`, `source` and `probe`. The package is described in [Python](python.md)
and in [`bindings/python`](../../bindings/python/README.md).

## Examples

Every example, Rust and Python, is listed in [Examples](examples.md) with what it shows and how to run it. Most
need no data and no arguments. Two to start with:

```sh
cargo run -p the --example pipeline               # the whole system on a made-up dataset
cd bindings/python && uv run python examples/read_ir.py
```

## Tests and checks

```sh
scripts/check.sh               # everything CI runs: format, lints, tests, docs, benchmarks once, examples, Python
scripts/check.sh --rust-only   # the Rust half
scripts/check.sh --python-only # the Python half
```

The Rust tests run through `testguard`, which keeps a memory and time budget for each test binary. Budgets, the
result cache and CI are on [Testing](../testing/README.md).

Smaller loops:

```sh
cargo test -p the-ingest                       # one crate: unit, integration and doc tests
cargo test -p the-ingest jobs::tests           # tests whose name matches
cargo test --release -p the-data -- --ignored  # tests on the real ZuCo 1.0 files (skipped by default)
cargo clippy --workspace --all-targets -- -D warnings
cargo doc --workspace --no-deps --open

cd bindings/python && uv run python -m pytest -q   # the Python package
cd tools/parity    && uv run python -m pytest -q   # the independent reader
```

Tests use small made-up files and never touch the network.
