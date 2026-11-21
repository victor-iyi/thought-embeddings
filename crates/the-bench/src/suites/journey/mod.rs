//! The `journey` suite: the paths a user takes today, each in series.
//!
//! | Benchmarks | What one iteration does | The count |
//! |---|---|---|
//! | `journey/obtain-2ds-3models` | fetches and builds two demo datasets and fetches three models from the Hub, in one `obtain` call | connections |
//! | `journey/obtain-2ds-3models/old-path` | the same, one step after another | connections |
//! | `journey/follow-10k` | follows a run as a writer adds 10,000 lines, one every 100 microseconds, until it ends | lines seen |
//! | `journey/dash-5-tabs` | five clients each load a run's page and hold its stream, opened after the newest line the page read, while 1,000 lines are written | none: time |
//! | `journey/dash-5-tabs/old-path` | the same, each stream opened from where the run stood before the lines were written | none: time |
//! | `journey/matrix-4-flex` | trains the four planned runs of the demo experiment on Flex, on one slot | none: time |
//! | `journey/matrix-4-flex/old-path` | the same runs in a second store, every overlap of the worker off; the same outcome | none: time |
//!
//! Every server listens on `127.0.0.1` and every dataset, run and model is synthetic. Where a stage later gives a
//! journey one call that does what these rows do in steps, it keeps the step-by-step body under a name of its own.
//! The Python probe's `journey/py-fold-prep` is not a row of this suite.

mod follow;
mod matrix;
mod obtain;
mod tabs;
#[cfg(test)]
mod tests;

/// Dataset number `index` of the journey and its host, for a test of the addresses they name.
///
/// # Errors
///
/// [`BenchError::Other`] when the host cannot start.
#[cfg(test)]
pub(crate) fn journey_dataset(
  index: usize,
) -> Result<(the::ingest::testing::Server, the::ingest::testing::Demo), BenchError> {
  obtain::dataset(index)
}

use crate::error::BenchError;
use crate::suite::Suite;

/// Lines of `journey/follow-10k`.
const FOLLOW_LINES: u64 = 10_000;

/// The same in a quick run.
const QUICK_FOLLOW_LINES: u64 = 200;

/// How long the writer of `journey/follow-10k` waits between two lines.
const FOLLOW_PACE: std::time::Duration = std::time::Duration::from_micros(100);

/// Clients of `journey/dash-5-tabs`.
const TABS: usize = 5;

/// The same in a quick run.
const QUICK_TABS: usize = 2;

/// Lines written while the tabs hold their streams.
const TAB_LINES: u64 = 1_000;

/// The same in a quick run.
const QUICK_TAB_LINES: u64 = 50;

/// Planned runs of `journey/matrix-4-flex`: one per seed it plans.
const MATRIX_RUNS: u64 =
  crate::suites::train::workers::JOURNEY_SEEDS.end - crate::suites::train::workers::JOURNEY_SEEDS.start;

/// Runs the journey suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a server, a run, a stream or a worker fails, or a result is not the one a row must
/// measure.
pub fn journey(suite: &mut Suite) -> Result<(), BenchError> {
  obtain::benchmarks(suite)?;
  follow::benchmarks(suite)?;
  tabs::benchmarks(suite)?;
  matrix::benchmarks(suite)
}
