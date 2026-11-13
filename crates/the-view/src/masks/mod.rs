//! Masks: which unit events (words, trials) have data, which epochs belong to each, and which samples of each
//! epoch are NaN, kept apart.
//!
//! Three masks a consumer combines as it needs, never merged here:
//!
//! - **fixated**: a unit has at least one fixation event beneath it. Only a dataset with fixation events has it;
//!   without, it is absent, not all false.
//! - **has samples**: a unit has at least one epoch in a given epochs view (a word with EEG under fixation epochs).
//! - **NaN per sample**: each epoch's NaN elements as sparse runs, with per-epoch counts; never per channel.
//!
//! And the join between the two tables, both ways: each epoch's unit, and each unit's epochs. A split names units
//! (its rows are rows of [`UNITS`] for the same unit kind), so this is how a fold's units become epochs.
//!
//! One artifact per (epochs artifact, unit kind), built on all cores. [`Masks`] reads it; its docs list the
//! artifact's files, how an epoch's elements are counted, and which unit an epoch belongs to.

mod build;
mod read;
mod tables;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

pub use read::Masks;
pub(crate) use tables::MaskTables;

/// The units table's file name.
pub const UNITS: &str = "units.npy";

/// The per-epoch NaN table's file name.
pub const NAN: &str = "nan.npy";

/// The NaN runs table's file name.
pub const NAN_RUNS: &str = "nan_runs.npy";

/// The file name of each epoch's unit.
pub const OWNERS: &str = "owners.npy";

/// The file name of the units' epochs.
pub const UNIT_EPOCHS: &str = "unit_epochs.npy";

/// The file name of the offsets into the units' epochs.
pub const UNIT_EPOCH_OFFSETS: &str = "unit_epoch_offsets.npy";

/// The value of [`OWNERS`] for an epoch that belongs to no unit: no event of the unit kind is its first anchor or
/// above it.
pub const NO_UNIT: i64 = -1;

// Closures hash no source code, so a change to what this module writes must bump this; `tests/masks.rs` pins output.
/// The masks producer's version.
pub const MASKS_VERSION: u32 = 3;

/// Columns of the units table.
pub mod unit {
  /// The recording's position in the dataset index.
  pub const RECORDING: usize = 0;
  /// The unit event's row in that recording.
  pub const EVENT: usize = 1;
  /// Fixation events beneath the unit, or [`UNKNOWN`] when the dataset has no fixation events.
  pub const FIXATIONS: usize = 2;
  /// Epochs of the epochs view that belong to the unit (their first anchor is the unit or lies beneath it).
  pub const EPOCHS: usize = 3;
  /// The number of columns.
  pub const WIDTH: usize = 4;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["recording", "event", "fixations", "epochs"];
  /// The fixations value of a dataset without fixation events.
  pub const UNKNOWN: i64 = -1;
}

/// Columns of the per-epoch NaN table.
pub mod nan {
  /// NaN elements in the epoch.
  pub const NAN: usize = 0;
  /// All elements in the epoch (rows x channels).
  pub const ELEMENTS: usize = 1;
  /// The number of columns.
  pub const WIDTH: usize = 2;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["nan", "elements"];
}

/// Columns of the NaN runs table.
pub mod run {
  /// The epoch's row in the epochs table.
  pub const EPOCH: usize = 0;
  /// The run's first element in the epoch.
  pub const FIRST: usize = 1;
  /// The run's length in elements.
  pub const LEN: usize = 2;
  /// The number of columns.
  pub const WIDTH: usize = 3;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["epoch", "first", "len"];
}

/// What one recording's masks hold, counted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskReport {
  /// Unit events.
  pub units: u64,
  /// Units with a fixation beneath them; `None` when the dataset has no fixation events.
  pub fixated: Option<u64>,
  /// Units with at least one epoch.
  pub with_samples: u64,
  /// Epochs with at least one NaN element.
  pub epochs_with_nan: u64,
  /// Epochs whose every element is NaN.
  pub epochs_all_nan: u64,
  /// NaN elements over the recording's epochs.
  pub nan: u64,
  /// All elements over the recording's epochs.
  pub elements: u64,
}
