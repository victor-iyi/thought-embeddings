//! The `runs` suite: that live is live, and what a run costs on disk: the journal, segments, the reader, the dashboard's
//! series and stream, and retention.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `journal/append` | writes a batch of scalar lines to the open stretch of a live run, then waits for the writer thread | lines |
//! | `segment/seal` | publishes a full state and seals the open stretch into a segment, on a run that has just worked | lines sealed |
//! | `reader/merge` | opens a run with sealed segments and a live stretch and merges them by sequence number | lines read |
//! | `reader/segments` | opens a run of many short sealed segments and reads each one | segments |
//! | `series/downsample-1e6` | reduces one series of a million points to at most two points per pixel | points |
//! | `stream/fan-out` | writes one line to a live run and waits until every subscribed stream has been sent it | subscribers |
//! | `chain/walk/64-segments/slow-tier` | opens a run of 64 sealed segments that only the tier holds, behind the counting slow tier | segments |
//! | `reader/open` | opens a reader on a local run of 64 segments with system samples | segments |
//! | `reader/open/no-system` | opens the same kind of run without reading its system samples | segments |
//! | `seal/compress` | seals a stretch of 100,000 scalar lines | lines |
//! | `retention/bound` | publishes one real full state and one `Weights` state of the default encoder, made before the clock, to a fresh store; prints the bytes a run can leave | bytes of a full state |
//! | `state/seal` | publishes one full state of six files, about 3 MiB in all, to a fresh store, its files written side by side | bytes |
//!
//! # Where the time goes
//!
//! A run's lines go through a bounded queue to a writer thread that appends each with one write; `journal/append`
//! waits for that thread to drain, so the time is the lines on disk, not the time to queue them. `segment/seal` is
//! the cost a run pays at each cadence state beyond the state's own bytes: the state here is the synthetic run's few
//! bytes, so the row reads as the fixed price of a state, a segment, the pins and the status. `retention/bound` prints
//! what a real state weighs.
//!
//! The dashboard row runs the real server on a loopback port and real event streams over it. Its time is dominated by
//! the tailer, which looks at each open journal four times a second: a figure near a quarter of a second says the
//! stream is as live as the tailer lets it be, and a larger one says a subscriber waited.
//!
//! # The dataset
//!
//! Every run is synthetic ([`the::runs::testing::Synthetic`]): lines of `loss/total` and `lr`, states of a few bytes.
//! A note under the table says how many lines and segments each row used.

mod baseline;
mod fanout;
mod journal;
mod retention;
mod series;
pub(crate) mod state;

use crate::error::BenchError;
use crate::suite::Suite;

/// Runs the runs suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails; [`BenchError::Other`] if a synthetic run, the dashboard or a model
/// cannot be made.
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // Only the reduction, on a small series.
/// let options = Options { filters: vec!["series/".to_owned()], ..Options::quick() };
/// let run = the_bench::run("runs", the_bench::suites::runs, &options)?;
///
/// let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
/// assert_eq!(names, ["series/downsample-1e6"]);
/// # Ok::<(), BenchError>(())
/// ```
pub fn runs(suite: &mut Suite) -> Result<(), BenchError> {
  journal::benchmarks(suite)?;
  series::benchmarks(suite)?;
  fanout::benchmarks(suite)?;
  retention::benchmarks(suite)?;
  baseline::benchmarks(suite)?;
  state::benchmarks(suite)?;

  Ok(())
}
