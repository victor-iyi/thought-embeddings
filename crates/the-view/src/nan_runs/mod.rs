//! NaN runs: where a stream's samples are NaN, per part, found once by reading every part file; every view then
//! answers "which of my samples are NaN" by binary search, never by reading samples.
//!
//! Two levels of artifact: one per large recording's stream, and one per (dataset, stream) that lays those end to
//! end with the runs of the small recordings, which it scans itself. Reading the samples is the one cost here that
//! grows with their bytes. With two levels a large recording pays it once, and its scan survives an interruption
//! or a change to another recording. A small recording gets no artifact: publishing one costs more than reading
//! the recording again.
//!
//! [`Nan`] reads the dataset's artifact. Its docs say how both are keyed and list their files.

mod build;
mod read;
mod scan;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

pub use read::Nan;
pub(crate) use read::{NanTable, overlapping};

/// The runs table's file name, in both artifacts.
pub const RUNS: &str = "runs.npy";

// Closures hash no source code, so a change to what the dataset's artifact holds must bump this; `tests/nan.rs` and
// `tests/masks.rs` pin output.
/// The version of the producer of a (dataset, stream)'s NaN runs.
pub const NAN_VERSION: u32 = 1;

// Bumped when the scan would find other runs in the same bytes, or the recording's table changes shape.
/// The version of the producer of one recording's NaN runs.
pub const NAN_RECORDING_VERSION: u32 = 1;

/// Columns of a (dataset, stream)'s runs table.
pub mod part_run {
  /// The recording's position in the dataset index.
  pub const RECORDING: usize = 0;
  /// The part, in the stream's part order.
  pub const PART: usize = 1;
  /// The run's first element in the part.
  pub const FIRST: usize = 2;
  /// The run's length in elements.
  pub const LEN: usize = 3;
  /// The number of columns.
  pub const WIDTH: usize = 4;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["recording", "part", "first", "len"];
}

/// Columns of one recording's runs table.
pub mod recording_run {
  /// The part, in the stream's part order.
  pub const PART: usize = 0;
  /// The run's first element in the part.
  pub const FIRST: usize = 1;
  /// The run's length in elements.
  pub const LEN: usize = 2;
  /// The number of columns.
  pub const WIDTH: usize = 3;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["part", "first", "len"];
}

/// What one recording's stream holds, counted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NanReport {
  /// Whether the recording has the stream.
  pub has_stream: bool,
  /// Elements over its parts.
  pub elements: u64,
  /// NaN elements over its parts.
  pub nan: u64,
  /// NaN runs over its parts.
  pub runs: u64,
}
