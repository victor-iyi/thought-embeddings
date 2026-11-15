# Using thought-embeddings

The commands: how to build, get a dataset in, look after the store, measure, test and debug. New words are in the
[glossary](../glossary.md).

- [Build](#build)
- [The `the` binary at a glance](#the-the-binary-at-a-glance)
- [Data: fetch, build, verify](#data-fetch-build-verify)
- [The store](#the-store)
- [Benchmarks](#benchmarks)
- [Python](#python)
- [Examples](#examples)
- [Tests and checks](#tests-and-checks)
- [Logging and debugging](#logging-and-debugging)
- [Stopping a run](#stopping-a-run)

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

Five more commands name later phases: `train`, `embed`, `transfer`, `decode`, `lens`. Each one says which
phase brings it and exits with status 2.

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

Exit statuses: 0 for success, 1 for a failure, 2 for a command whose phase is not built, 130 for a run stopped by
an interrupt. The definitions are in `crates/the-cli/src/main.rs` (`Cli`, `Command`) and `crates/the-cli/src/host.rs`
(`INTERRUPTED`, `NOT_BUILT`). `the <command> --help` prints every option.

Where the folders are, and how `.env` works, is on its own page: [Configuration](configuration.md).

## Data: fetch, build, verify

Each [dataset](../glossary.md#dataset) has one id. `the datasets` lists them. Two are implemented today: `zuco1`
(ZuCo 1.0) and `zuco2` (ZuCo 2.0). Each is tens of gigabytes; ZuCo 2.0's 36 files are 67.3 GB
(`datasets/registry.toml`, the `size` field of `zuco2`).

```mermaid
flowchart LR
  fetch["the ingest fetch"] --> data["res/data/&lt;id&gt;"]
  data --> build["the ingest build"] --> store[("res/store<br/>native parse + THE-IR, pinned")]
  parity["tools/parity"] --> digests["res/parity/&lt;id&gt;"]
  store --> verify["the ingest verify"]
  digests --> verify
```

```sh
the ingest fetch  --dataset zuco2          # download into res/data/zuco2
the ingest build  --dataset zuco2          # parse, lower to THE-IR, index, pin
the ingest build  --dataset zuco2 --fetch  # both in one step
the ingest status --dataset zuco2          # what is built: sources, native artifact, parity
```

What to know:

- `--dataset` defaults to `zuco1`. `status` without it shows every implemented dataset.
- **Fetch** downloads several files at once (`--downloads N`, at most 6, which is also the default; `build --fetch`
  takes it too). It resumes a partial file and checks each file's checksum. It prints two byte counts. "Added" is
  the size of the files it completed, a resumed file's earlier part included. "Received" is what came from the hosts.
  It also lists leftover partial files that no download will complete; it never removes them.
- **Build** reads each source file once. It [parses](../glossary.md#native-parse) it, [lowers](../glossary.md#lowering)
  it to THE-IR, then writes the indexes and [pins](../glossary.md#pin) them. `the ingest parse` is another name for it.
- A second build on unchanged files does no work: every step is found in the store.
- `--jobs N` sets how many files a build or a verify works on at once. The default is the number of cores, or fewer
  on a machine with little memory. A fetch takes `--downloads` (`--jobs` is still accepted there as its old name).
- If the files are already on disk, point `--source DIR` at them.

**Verify** compares our parse with an [independent reader](../glossary.md#independent-reader): scipy for ZuCo 1.0,
h5py for ZuCo 2.0. First write the reference digests, once. Then check:

```sh
uv run --project tools/parity python -m parity res/data/zuco2/'Matlab files'/*.mat --dataset zuco2
the ingest verify --dataset zuco2
```

- The Python tool writes into `res/parity/<id>` unless `--out` says otherwise. It skips files it already digested;
  `--force` does them again. `--jobs N` digests N files at once.
- `the ingest verify` fails if any file has no reference digest. `--allow-missing` lets it pass; the dataset then
  stays unverified. It also fails if any file's parity failed, in this run or an earlier one.
- A second verify digests nothing: each digest is in the store.

**Inspect** one file without building it:

```sh
the ingest probe <file.mat>   # every field path with its classes, storage types, dims and counts
```

`probe` reads MAT v5 files. It refuses a v7.3 file and says so.

The engine behind these commands is described in [The ingest engine](../ingest/README.md).

## The store

```sh
the store status                   # artifacts, bytes, pins, stale staging, quarantine, remote tier
the store ls                       # every artifact: key, size, kind
the store verify [KEY] [--force]   # check artifacts against their manifests; all of them without a KEY
the store pins                     # list the pins
the store pin NAME KEY             # keep an artifact, and its inputs, through gc
the store unpin NAME
the store gc [--apply]             # report what no pin reaches; --apply removes it
the store push --remote DIR        # copy local artifacts the remote tier lacks
```

- `KEY` is a whole key (64 hexadecimal characters) or its first 4 or more, as long as they name one artifact
  (`crates/the-cli/src/store/key.rs`, `KeyArg`).
- `verify` trusts a file whose [stamp](../glossary.md#stamp) still matches. `--force` hashes every file. It checks every
  artifact on every core, then exits with status 1 if any failed.
- `gc` only reports unless you pass `--apply`. `--staging-hours N` sets how old a leftover staging folder or a
  quarantined artifact must be before it counts as stale (default 24; 0 means all of them).
- `push` needs a remote tier: `--remote DIR` or `THE_STORE_REMOTE`.

How the store works is in [The store](../store/README.md).

## Benchmarks

There are two ways to run the benchmarks. Both print the same tables. How to read a table is in
[Performance](../design/performance.md).

From the binary, in the store it is given:

```sh
the bench                                # the crate table, then every suite: measured, saved, compared
the bench --suite store                  # one suite; --suite may be repeated
the bench --suite store blake3 publish   # only benchmarks whose name contains "blake3" or "publish"
the bench --quick                        # every benchmark once on tiny inputs; nothing saved
the bench --no-save                      # measure and print; save nothing
the --json bench --suite view            # one JSON document: { "runs": [...], "crates": [...] }
```

From Cargo, one bench target per suite:

```sh
cargo bench -p the-bench                    # every suite
cargo bench -p the-bench --bench store      # one suite: store, formats, ir, ingest, data, view, corpus
cargo bench -p the-bench -- blake3          # only benchmarks whose name contains "blake3"
cargo bench -p the-bench -- --no-save       # measure and print; save nothing
cargo bench -p the-bench -- --json          # the report as JSON
cargo bench -p the-bench -- --help          # every option
cargo test  -p the-bench --benches          # a smoke run: each benchmark once, nothing saved

cargo bench -p the-bench --bench corpus -- --corpus zuco1   # build a real dataset in a child process
```

Three suites are not in a plain `the bench`:

| Suite     | Why                                                         | Run it with                                                |
| --------- | ----------------------------------------------------------- | ---------------------------------------------------------- |
| `formats` | it reads files made by test writers, which `the` leaves out | `cargo bench -p the-bench --bench formats`                 |
| `data`    | the same                                                    | `cargo bench -p the-bench --bench data`                    |
| `corpus`  | it builds a real dataset in child processes                 | `cargo bench -p the-bench --bench corpus -- --corpus <id>` |

`cargo run -p the-cli --features fixtures -- bench` builds a `the` that has `formats` and `data` too.

Before its tables, `the bench` prints one row per crate: its phase, whether it is built, and what it holds. So the
crate table never waits for a suite.

A debug build (`cargo run -p the-cli -- bench`) measures a debug build:

- It warns before it starts, and its report says `profile: debug`.
- Its timings are far slower than a release build's. A debug report is compared only with other debug reports.
- To measure, build in release: `cargo run --release -p the-cli -- bench`. For a smoke run, add `--quick`.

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

## Logging and debugging

```sh
the -v ingest build                          # debug logs; -vv for trace; -q for warnings only
THE_LOG=the_ingest=trace the ingest build    # a filter; it wins over -v and -q
the ingest build --log-json res/logs/build.jsonl --trace-chrome res/logs/build.json
RUST_BACKTRACE=1 cargo run -p the-cli -- ingest status
```

- `--log-json` and `--trace-chrome` create the folders their paths need.
- The two files have a level of their own: debug and above (trace with `-vv`), or what `THE_LOG` says. So a quiet
  console still leaves a detailed log.
- When the run ends, every queued log line is written before the process exits
  (`crates/the/src/telemetry/log_writer.rs`, `LogGuard`).

In Python, `the.init_logging()` sends the same events to the `logging` module.

## Stopping a run

| You press                | What happens                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------ |
| Ctrl-C once (or SIGTERM) | the run stops at its next safe point and exits with status 130                       |
| Ctrl-C a second time     | the process exits at once, after flushing the log files (it waits at most 2 seconds) |

The two-second limit is `LAST_FLUSH` in `crates/the-cli/src/host.rs`. A run that ends normally has no limit: it
waits for every log line.

The safe points:

| Command            | Stops                                                              |
| ------------------ | ------------------------------------------------------------------ |
| `the ingest ...`   | at its next checkpoint. Finished files stay; a rerun does the rest |
| `the store verify` | before the next artifact. The rows it finished are printed         |
| `the store gc`     | before the next removal. What was removed stays removed            |
| `the bench`        | after the suite that is running. No further suite starts           |

Other commands are short: they run to their end, then exit with status 130.

A hangup (SIGHUP) is not handled. A run started under `nohup` survives it. Without `nohup`, a hangup ends the
process at once; a rerun then does only the rest. The rules are in the module docs of `crates/the-cli/src/main.rs`
and in `crates/the-cli/src/host.rs` (`install_interrupt`).
