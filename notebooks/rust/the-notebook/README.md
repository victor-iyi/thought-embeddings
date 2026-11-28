# the-notebook

Small, non-generic helpers for the Rust notebooks. The kernel `the-rust` (`notebooks/kernel`) adds this crate, so a
notebook's first cell says `use the_notebook as nb;`. Every cell is plain Rust in the evcxr style: variables live
across cells, and the last expression of a cell shows itself. A cell is a line or two:

```rust
use the_notebook as nb;

let book = nb::must(nb::open());
```

```rust
let plan = nb::must(book.plan("demo", "demo"));

nb::table(&nb::must(book.plan_frame(&plan)))
```

## What a cell calls

| Call | What it does |
| --- | --- |
| `nb::open()` | opens the session's context from the environment, once: `&'static Context`, kept for later cells |
| `nb::must(result)` | the value, or the notebook stops with the error's text |
| `nb::stop(why)` | writes `STOP: why` on the error stream and ends the cell's process with status 1 |
| `book.plan(experiment, dataset)` | plans: nothing trains |
| `book.plan_frame(&plan)` | the plan as a frame |
| `book.run(&planned)` | trains a run, or finds its record |
| `book.evaluate(&run)` | the held-out report, done once |
| `book.trained_on(&run)`, `book.status_of(&run)` | the device the run trained on, and the status strip that names it |
| `book.scalars(&run)`, `nb::runs::report_rows(&report, &label)` | a run's curves and a report's cards as frames |
| `book.devices()`, `nb::devices::backends()` | the devices and the backends of this build |

> [!IMPORTANT]
> A failed `?` does not stop a notebook: the kernel prints it and runs the next cell. The end of the cell's process
> is the one stop every front end keeps, so a cell takes a value with `nb::must`.

evcxr links this crate into each cell's library, so each cell has its own copy of every static. A cell run again
opens an equal context without an error, and the `book` an earlier cell kept serves later cells. For the same reason
`book.plan`, `book.run` and `book.evaluate` set the compute runtime up before they compute; a cell that makes tensors
itself calls `book.runtime()` first.

## Values that show themselves

Each has an `evcxr_display(&self)`, which evcxr calls on a cell's last expression. A cell shows one value this way.

| Value | Shown as |
| --- | --- |
| `nb::table(&df)` (`.rows(n)`, default 20) | an HTML table with its height and width in the caption |
| a `Figure` (`nb::figures::scores`, `curves`) | the plot with its footer: dataset, gallery, basis, chance, n and the status strip |
| `nb::report(&report)` | the system's own card text, never redrawn |

A figure is HTML that loads plotly.js from its CDN when the page lacks it.

## Modules

| Module | What it holds |
| --- | --- |
| `kernel` | `open`, `stop`, `must` |
| `context`, `env` | the store, catalogue, model registry, device and cancel token, opened from the environment |
| `devices` | the devices and backends of this build, as a frame |
| `plans` | plan an experiment, a plan as a frame |
| `runs` | train a planned run, evaluate it, its report as text and frames, scalars |
| `report` | a report's cards as frames |
| `stages` | the guard that writes a stage's marks |
| `output`, `display` | values that show themselves, and the HTML behind them |
| `figures`, `theme` | training curves and held-out score figures in the dashboard's colours |
| `metrics` | the metric names frames and figures use (`top-1`, `MRR`, ...) |
| `status` | the status strip a figure carries in its footer |

It re-exports the facade (`nb::the`), `polars`, `plotly`, `rayon` and `serde_json`, so a cell names one dependency.

## Rules it keeps

- Every score frame row carries its chance level, its basis and how many floors it cleared. A score figure refuses a
  row without its chance level, basis, value or interval.
- A figure is shown with the status strip in its footer: the device (Flex and Metal are the checked backends; any
  other is a first run), encoder parity, and the scratch and fixture marks. A strip is built from records, never typed.
- A plan, a run and an evaluation each open a stage. A run or an evaluation the store already held is marked `hit`; a
  plan only when this store already pinned the very plan returned. The marks are written only when `THE_NB_SESSION`
  names a folder.

## Environment

`nb::open()` needs nothing set. With no variable it works in the demo workspace, which it writes (or finds unchanged)
at `res/notebooks/rust-demo` of the repository this crate was built in, with the demo's own store, marked as a
fixture, on the device `auto`.

| Variable | What it names | When unset |
| --- | --- | --- |
| `THE_NB_WORKSPACE` | the working workspace | the demo workspace |
| `THE_STORE` | the local store | `res/store` in the working workspace |
| `THE_NB_DEVICE`, else `THE_DEVICE` | the device (`metal`, `cuda:0`, `flex`) | `auto` |
| `THE_NB_FIXTURE` | `1`: the workspace holds synthetic data | a fixture only for the demo workspace |
| `THE_NB_TIER` | a folder attached as the store's remote tier | no tier |
| `THE_NB_SESSION` | a folder for the stage marks (`stages.jsonl`) | no marks |
| `THE_NB_ROOT` | the repository workspace, for the dashboard's colours | the built-in copy of the colours |

Every path must be absolute. The demo's data lives in its own store, so a `THE_STORE` that names another folder is
refused there. `THE_STORE_REMOTE` is not read.

## Features

`testing` is on by default: it holds the demo workspace. `cuda`, `metal`, `rocm` and `vulkan` are forwarded to the
facade.

> [!WARNING]
> CUDA, ROCm and Vulkan builds are UNVERIFIED here.

## Its own workspace and lock

The crate has its own `[workspace]` table, so building it changes no repository manifest. The kernel is built on its
`Cargo.lock`, which is the root lock plus what polars and plotly add. To re-derive it, run `notebooks/tools/nb.py
lock`, or copy the root `Cargo.lock` into this folder and run `cargo metadata --format-version 1` here. Never
`cargo update`. Every other cargo command here takes `--locked`, so it cannot rewrite the lock. `notebooks/tools/nb.py
check` compares the lock with the root lock.

`tests/manifest.rs` checks that each dependency shared with the root's `[workspace.dependencies]` is required as the
root requires it, and that the `[workspace.lints]` table is the root's.

## Checks

From the repository workspace:

```sh
cargo fmt --check --manifest-path notebooks/rust/the-notebook/Cargo.toml
cargo clippy --locked --all-targets --manifest-path notebooks/rust/the-notebook/Cargo.toml -- -D warnings
cargo test --locked --manifest-path notebooks/rust/the-notebook/Cargo.toml
RUSTDOCFLAGS=-Dwarnings cargo doc --no-deps --locked --manifest-path notebooks/rust/the-notebook/Cargo.toml
```

They build into `notebooks/rust/the-notebook/target`. `tests/evcxr.rs` drives the real `evcxr` REPL with the crate
as a `:dep` and says it is skipped when `evcxr` is not on `PATH`; its first run builds the dependency tree again
under evcxr's profile. `tests/work.rs` trains and evaluates a demo run.
