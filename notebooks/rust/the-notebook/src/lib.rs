//! # the-notebook
//!
//! Non-generic helpers that keep a Rust notebook cell to a line or two. The kernel adds this crate; a notebook's first
//! cell says `use the_notebook as nb;`, and every cell is plain Rust in the evcxr style: variables live across cells,
//! and the last expression of a cell shows itself (`nb::table(&df)`, a figure, a report). A failed
//! `?` does not stop a notebook, so a cell takes a value with [`must`].
//!
//! | Module | What it holds |
//! |---|---|
//! | [`kernel`] | [`open`] (the kernel's one context), [`stop`] and [`must`] (the notebook stops here) |
//! | [`context`] | the store (tier passed explicitly), catalogue, registry, device and cancel token of the session |
//! | [`mod@env`] | the session as the environment describes it; the demo workspace when nothing is set |
//! | [`devices`] | the devices and backends of this build |
//! | [`plans`] | plan an experiment, and the plan as a frame |
//! | [`runs`] | train, evaluate, reports as frames and text, scalars |
//! | [`stages`] | the stage marks written around every plan, run and evaluation |
//! | [`output`] | values that show themselves: [`table`], [`report()`], the context |
//! | [`display`] | the HTML behind them: tables, and plotly figures that load themselves |
//! | [`figures`], [`theme`] | figures over the frames, in the dashboard's colours |
//! | [`metrics`] | the metric names frames and figures use, as the cards print them |
//! | [`status`] | the status strip a figure carries in its footer |
//!
//! The facade, polars, plotly, rayon and `serde_json` are re-exported, so a cell names one dependency.
//!
//! # Examples
//!
//! Cells of a notebook, one per line; the last expression of each is shown:
//!
//! ```no_run
//! use the_notebook as nb;
//!
//! # fn main() {
//! let book = nb::must(nb::open());
//! let plan = nb::must(book.plan("demo", "demo"));
//! nb::table(&nb::must(book.plan_frame(&plan))).rows(10)
//! # .evcxr_display();
//! # }
//! ```
//!
//! A cell that maps on a pool of its own size, through the re-exported rayon:
//!
//! ```
//! use the_notebook::rayon::prelude::*;
//! use the_notebook::rayon::ThreadPoolBuilder;
//!
//! let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
//! let squares: Vec<u64> = pool.install(|| (0..4_u64).into_par_iter().map(|x| x * x).collect());
//!
//! assert_eq!(squares, [0, 1, 4, 9], "collected in index order on any number of threads");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod context;
pub mod devices;
pub mod display;
pub mod env;
pub mod error;
pub mod figures;
mod frames;
pub mod kernel;
pub mod metrics;
pub mod output;
pub mod plans;
pub mod report;
pub mod runs;
pub mod stages;
pub mod status;
pub mod theme;

pub use context::Context;
pub use error::{NbError, NbResult};
pub use frames::short;
pub use kernel::{must, open, stop};
pub use output::{report, table};
pub use stages::{Stage, StageOutcome};
pub use status::{Parity, Status};
pub use {plotly, polars, rayon, serde_json, the};
