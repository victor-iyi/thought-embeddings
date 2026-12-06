# Using thought-embeddings

What to type. New words are in the [glossary](glossary.md).

## First run

![A terminal types the first-run commands while a folder tree fills: the build makes target/debug/the, the demo
example writes res/demo with its catalogue, registry and store, the plan adds six pending runs, the run trains S1
and files its report, and the same command again is a hit](img/guide-first-run.svg)

No data and no download: the [demo workspace](glossary.md#demo-workspace) holds synthetic datasets and a tiny text
encoder. You need [rustup](https://rustup.rs) (the pinned toolchain installs itself). Start at the root of the
[workspace](glossary.md#workspace):

```sh
cargo build -p the-cli                                  # once: target/debug/the (--release for real data)
cargo run -p the --example demo_workspace -- res/demo   # prints what it made
cd res/demo && alias the=../../target/debug/the         # commands find the catalogue from the working directory
unset THE_STORE                                         # or the commands read another store

the train plan demo --dataset demo --arms base --seeds 1    # one pending run per held-out subject, with its key
the train run  demo --dataset demo --held-out S1 --seed 1   # trains, then prints the held-out score
the runs ls                                                 # state, progress and id of every run
the runs show ID                                            # ID: the id `the runs ls` prints, or its start
```

The score comes with its [basis](glossary.md#basis), its chance level and its [floors](glossary.md#floor); so short
a run clears no floor, and says so. Run it again: the [run](glossary.md#run) is found in the
[store](glossary.md#store) and nothing trains.

```sh
the runs pause ID ; the runs resume ID ; the runs stop ID   # steer a run that is still training
the train resume ID                                         # start a stopped run again; it evaluates as its start chose
the train run demo --arm band2 --dataset demo --held-out S1 --seed 1
the runs diff ID OTHER                                      # the recipe fields in which two runs differ
the runs export ID --format csv --out res/base-s1.csv       # or --format tfevents, for TensorBoard
the dash                                                    # open the address it prints
```

## The commands

| Job                                                                              | Command                                                                          |
| -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| see the datasets, and which are built here                                       | `the datasets`                                                                   |
| download and build a [dataset](glossary.md#dataset)                              | `the ingest build --dataset zuco1 --fetch`                                       |
| check the parse against an independent reader                                    | `the ingest verify --dataset zuco1`                                              |
| get datasets and models in one call                                              | `the obtain --dataset zuco1 --model e5-base-v2`                                  |
| plan an experiment, then train it                                                | `the train plan EXP --dataset ID`, `the train run ...`, `the train matrix ...`   |
| list, read and steer runs                                                        | `the runs ls`, `the runs show ID`, `the runs pause ID`                           |
| score embeddings; rank the floors                                                | `the verdict score --embeddings F.npz`, `the verdict floors --dataset ID --loso` |
| watch runs in a browser                                                          | `the dash`, or `the dash snapshot --plan PLAN --out FILE` for one HTML file      |
| start, pause or stop training, checks, pushes and model downloads from a browser | `the dash`, page Operate (and Sync, Models)                                      |
| see what the store holds, and free space                                         | `the store status`, `the store gc` (reports), `the store gc --apply`             |

`the COMMAND --help` lists every flag; `--json` makes every built command print JSON (`transfer`, `decode` and
`lens` are not built yet and only say so). An id or a [key](glossary.md#key) may
be cut to its first characters.

## Where things live

```text
thought-embeddings/              the workspace: the folder that holds experiments/catalog.toml
├── .env                         your defaults for the THE_* variables      git-ignored
├── experiments/catalog.toml     the experiments that may run
├── datasets/registry.toml       every dataset the project knows
├── models/registry.toml         the text models
└── res/                         everything read or made                    git-ignored
    ├── data/<id>/               one dataset's source files, read only      $THE_DATA/<id>     --source DIR
    ├── parity/<id>/             the independent reader's digests           $THE_PARITY/<id>   --parity DIR
    ├── store/                   every artifact                             $THE_STORE         --store DIR
    └── tmp/                     scratch of examples and tests, removed when they end
```

The first one set wins: a flag -> a shell variable -> [`.env`](glossary.md#dotenv) -> the folder under `res/`. A
variable holds an absolute path. Outside a workspace there is no default store: pass `--store` or set `THE_STORE`.

| Variable           | Sets                                                                                        |
| ------------------ | ------------------------------------------------------------------------------------------- |
| `THE_DATA`         | the parent folder of the source files; the dataset id is added                              |
| `THE_STORE`        | the local store; set it to share one store between clones                                   |
| `THE_STORE_REMOTE` | a [remote tier](glossary.md#tier-remote): a folder the store also reads from and uploads to |
| `THE_DEVICE`       | the device a run uses when nothing else names one (`auto`, `flex`, `metal`, `cuda:1`)       |
| `THE_LOG`          | a log filter such as `the_ingest=trace`; wins over `-v` and `-q`                            |
| `THE_NO_DOTENV`    | any value turns the `.env` file off                                                         |

`.env` holds lines such as `THE_DATA="/Volumes/External/data"`. Only `THE_*` names are read, by the binary and by
`import the` (`crates/the/src/dotenv.rs`). An [artifact](glossary.md#artifact) stays in the store until
`the store gc --apply` removes what no [pin](glossary.md#pin) reaches.

<!-- markdownlint-disable no-inline-html -->
<a id="one-package-two-names"></a>

## Python: one package, two names

![A shim run by import the adds a second name to sys.modules for every loaded module, so the and
thought_embeddings reach one object that uses the same store and keys as the binary](img/guide-python.svg)

The distribution is `thought-embeddings`, and `the is thought_embeddings`. If another package named `the` is
installed, write `import thought_embeddings as the`. Install with `cd bindings/python && uv sync`, which builds the
Rust extension; after moving the repository, make the environment again (`uv venv --clear && uv sync`).

```python
import asyncio
import contextlib
import tempfile

import the

demo = the.demo_workspace(tempfile.mkdtemp())            # synthetic data, no download
store = the.Store(demo.store)                            # the.Store() opens res/store, or $THE_STORE

with contextlib.chdir(demo.root):                        # the catalogue is found from the working directory
    plan = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])
    run = the.train.run(store, plan[0], device='flex')   # blocks; Ctrl-C stops it and keeps its state
print(run.report()['text'])                              # the scorecard: each metric with its basis and floors
other = asyncio.run(the.aio.demo_workspace(tempfile.mkdtemp()))   # the awaitable form: same arguments, same result
```

Every long call takes `cancel=` and has an [awaitable](glossary.md#awaitable) twin in
[`the.aio`](glossary.md#the-aio), one module per area (`the.aio.ingest.fetch`, `the.aio.train.plan`). Inside a
coroutine use the `the.aio` name: the blocking one would block the loop. Arrays come back as read-only NumPy views of
the stored files, with no copy. The package reference is [`bindings/python/README.md`](../bindings/python/README.md).

## Examples: which one to read first

| You want to                                           | Run                                                               |
| ----------------------------------------------------- | ----------------------------------------------------------------- |
| see the whole system on a made-up dataset             | `cargo run -p the --example pipeline`                             |
| understand the store: produce once, hit, pin, collect | `cargo run -p the-store --example walkthrough`                    |
| add a dataset: the smallest complete adapter          | `cargo run -p the-ingest --example csv_dataset`                   |
| go from a dataset to the samples a fold trains on     | `cargo run -p the-view --example fold_to_samples`                 |
| score embeddings against floors kept in the store     | `cargo run -p the-verdict --example reading_gallery`              |
| train one run and read its held-out report            | `cargo run -p the-train --features testing --example scratch_run` |
| see the dashboard on synthetic runs                   | `cargo run -p the-dash --example serve_synthetic`                 |
| read any dataset from Python                          | `cd bindings/python && uv run python examples/data/read_ir.py`    |

Each one makes its own small input, takes no arguments and ends by itself. `cargo run -p CRATE --example` with no
name lists that crate's examples. The Python scripts are listed in
[`bindings/python/examples/README.md`](../bindings/python/examples/README.md).

## Benchmarks and logging

```sh
the bench --suite store                  # one suite: measured, saved, compared with the run before
the bench --quick                        # every benchmark once on tiny inputs; nothing saved
cargo bench -p the-bench --bench store   # the same suite from Cargo; `-- --no-save`, `-- --json`, a name filter

the -v ingest build                                # debug logs; -vv trace; -q warnings only
the ingest build --log-json res/logs/build.jsonl   # a detailed log file, even with a quiet console
```

Read a row left to right: `time (median)` and `spread` (how much the samples disagree), `peak heap` and
`allocations`, [`ops`](glossary.md#ops) (an exact count, such as tier calls), then `vs previous`. Heap figures and
counts are exact. Timings are noise unless both runs are release builds on a quiet machine. The
[suites](glossary.md#suite) are the names in `ALL` (`crates/the-bench/src/suites/mod.rs`).

Ctrl-C once stops a command at its next safe point (a training run first saves its state) and exits with status
130 (`crates/the-cli/src/host.rs`, `INTERRUPTED`). The same command again does only the rest.

## Tests

![testguard runs each test binary against its memory and time budgets from ci/budgets.toml: two pass and file
their keys in the result cache, one is skipped because its key is cached, and one that grows past its memory
budget fails](img/guide-tests.svg)

One script runs every check: format, clippy, tests, benchmarks once, examples, docs, the Python package. Run it
before you hand work over; its flags run one part.

| Command                                                             | Runs                                                        |
| ------------------------------------------------------------------- | ----------------------------------------------------------- |
| `scripts/check.sh`                                                  | everything                                                  |
| `scripts/check.sh --rust-only`, `--python-only`                     | one half                                                    |
| `scripts/check.sh --rust-lint`, `--rust-test`                       | the Rust half's rustfmt, clippy and docs, or its tests      |
| `scripts/check.sh --docs-only`                                      | what a docs change can break: links, citations, `cargo doc` |
| `cargo run -p the-testguard -- run -- --workspace --exclude the-py` | the Rust tests under their budgets                          |
| `cd bindings/python && uv run python -m pytest -q`                  | the Python tests                                            |

[testguard](glossary.md#testguard) (`tools/testguard`) runs the Rust tests under the memory and time budgets in
`ci/budgets.toml`, whose header states the rule the figure shows (`tools/testguard/src/budgets/mod.rs`,
`Budgets::render`). With `run --cache DIR` (`TESTGUARD_CACHE` for `scripts/check.sh`), a binary that passed is
skipped while nothing it reads has changed. A new test binary needs an entry; measure it, never guess:
`cargo run -q -p the-testguard -- run --update-budgets -- --package the-verdict`.
