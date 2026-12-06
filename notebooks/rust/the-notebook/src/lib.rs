//! # the-notebook
//!
//! What a Rust notebook shows, and nothing it teaches: tables, figures, report cards and the colours they use. The
//! cells call the system itself (`the::store`, `the::train`, `the::verdict`, ...) step by step; this crate only turns
//! the values they return into something to look at. The kernel adds it; a notebook's first cell says
//! `use the_notebook as nb;`. Every cell is plain Rust in the evcxr style: variables live across cells, and the last
//! expression of a cell shows itself. A failed `?` does not stop a notebook, so a cell takes a value with [`must`].
//!
//! | Module | What it holds |
//! |---|---|
//! | [`kernel`] | [`stop`] and [`must`]: the notebook stops here, with one line |
//! | [`devices`] | the devices and backends of this build, as a frame |
//! | [`plans`] | a plan as a frame |
//! | [`runs`], [`mod@report`] | a report's cards as frames' rows and as text; [`RunLabel`](report::RunLabel) |
//! | [`output`] | values that show themselves: [`table`], [`report()`] |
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
//! # let (store, plan): (nb::the::store::Store, nb::the::train::Plan) = todo!();
//! nb::table(&nb::must(nb::plans::frame(&store, &plan))).rows(plan.runs.len())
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

pub mod devices;
pub mod display;
pub mod error;
pub mod figures;
mod frames;
pub mod kernel;
pub mod metrics;
pub mod output;
pub mod plans;
pub mod report;
pub mod runs;
pub mod status;
pub mod theme;

pub use error::{NbError, NbResult};
pub use frames::short;
pub use kernel::{must, stop};
pub use output::{report, table};
pub use status::{Parity, Status};
pub use {plotly, polars, rayon, serde_json, the};
