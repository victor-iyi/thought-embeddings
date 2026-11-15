//! The `ir` suite: THE-IR, from a recording written to a dataset index read back.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `recording/write` | writes a recording: two streams, events, extents, features | bytes of samples |
//! | `recording/write/one-long-span` | writes the same neural samples as one continuous span, as a raw EEG file has | bytes of samples |
//! | `recording/open` | opens it: maps every table and checks every invariant | span, event and extent rows |
//! | `recording/read/*` | reads every epoch of the neural stream, on one core and on all | bytes of samples read |
//! | `dataset/build` | indexes a dataset's recordings and writes the index and its texts | event rows walked |
//! | `dataset/open` | opens that index and checks every text against its id | texts |
//! | `text/intern/*` | adds texts to a text table: new ones, and ones it already holds | texts |
//! | `text/read` | reads a text table from disk and checks every text against its id | texts |
//!
//! An epoch is one extent: the samples of a stream that one event covers. A sentence's epoch is its whole span, and
//! each fixation's epoch is a part of that span. So reading every epoch reads each sample twice, and the rate counts
//! it twice.
//!
//! Samples are read through a memory map, which is not heap. The reading rows show almost no heap: that is what the
//! layout is for.

mod dataset;
mod fixture;
mod recording;
mod text;

use the::store::Producer;

use crate::error::BenchError;
use crate::suite::Suite;

/// Runs the IR suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails: THE-IR refuses a write or a read, or a result is not what the
/// benchmark must measure (a recording with a row missing, say).
pub fn ir(suite: &mut Suite) -> Result<(), BenchError> {
  recording::benchmarks(suite)?;
  dataset::benchmarks(suite)?;

  text::benchmarks(suite)
}

/// The producer of every artifact this suite publishes into its scratch stores.
fn producer() -> Producer {
  the::store::producer!("the-bench/ir-suite", 1)
}
