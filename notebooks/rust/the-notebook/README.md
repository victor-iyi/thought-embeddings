# the-notebook

What the Rust notebooks show: tables, figures, report cards and their colours. The kernel `the-rust`
(`notebooks/kernel`) adds this crate, so a notebook's first cell says `use the_notebook as nb;`. Every cell is plain
Rust in the evcxr style: variables live across cells, and the last expression of a cell shows itself.

The work itself is never here. A Rust notebook is for reading the code, so its cells call the system directly, and
this crate only turns what those calls return into something to look at:

```rust
use the_notebook as nb;

use nb::the;

let plan = nb::must(the::train::plan(&store, &catalog, "demo", "demo", &Default::default(), &provider, &cancel));

nb::table(&nb::must(nb::plans::frame(&store, &plan)))
```

## What a cell calls

| Call | What it does |
| --- | --- |
| `nb::must(result)` | the value, or the notebook stops with the error's text |
| `nb::stop(why)` | writes `STOP: why` on the error stream and ends the cell's process with status 1 |
| `nb::plans::frame(&store, &plan)` | a plan as a frame, with whether the store holds each run's record |
| `nb::devices::backends()`, `nb::devices::devices(&settings)` | the backends of this build, and its devices as a frame |
| `nb::report::RunLabel::new(&key, &spec, fixture)` | how frames and figures name a run |
| `nb::runs::report_rows(&report, &label)` | a report's cards as frames' rows: `.scores()`, `.floors()` |
| `nb::Status::new(device, fixture)` | the status strip a figure carries; `.run(&label)`, `.report(&report)` add to it |

> [!IMPORTANT]
> A failed `?` does not stop a notebook: the kernel prints it and runs the next cell. The end of the cell's process
> is the one stop every front end keeps, so a cell takes a value with `nb::must`.

evcxr links this crate and the facade into each cell's library, so each cell has its own copy of every static:
`notebooks/kernel/README.md` says what that asks of a cell, and `tests/evcxr.rs` shows it.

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
| `kernel` | `stop`, `must` |
| `devices` | the devices and backends of this build, as a frame |
| `plans` | a plan as a frame |
| `runs`, `report` | a report's cards as text and as frames; `RunLabel` |
| `output`, `display` | values that show themselves, and the HTML behind them |
| `figures`, `theme` | training curves and held-out score figures in the dashboard's colours |
| `metrics` | the metric names frames and figures use (`top-1`, `MRR`, ...) |
| `status` | the status strip a figure carries in its footer |

It re-exports the facade (`nb::the`), `polars`, `plotly`, `rayon` and `serde_json`, so a cell names one dependency.

## Rules it keeps

- Every score frame row carries its chance level, its basis and how many floors it cleared. A score figure refuses a
  row without its chance level, basis, value or interval.
- A figure is shown with the status strip in its footer: the device (Flex and Metal are the checked backends; any
  other is a first run), encoder parity, and the scratch and fixture marks. A strip is built from records; the one
  value a notebook states is the fixture mark, for a demo or fixture workspace it opened.
- The dashboard's colours come from the repository this crate was built in, else from a built-in copy.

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
