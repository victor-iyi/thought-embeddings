//! Epochs: which samples of which stream each event contributes, as an index into THE-IR, never a copy.
//!
//! An [`Epoch`] spec names an anchor event kind and a stream, a [`Window`] (the anchor's own extent, or a fixed window
//! locked to its onset) and a [`Policy`] for anchors that share a parent (a word's several fixations). Applied to a
//! dataset it gives one artifact, keyed by the spec and every recording's key.
//!
//! [`Epochs`] reads that artifact. Its docs list the artifact's files and the order of their rows.

mod build;
mod open;
mod placement;
mod read;
mod spec;
mod tables;
#[cfg(test)]
mod tests;

pub use open::Epochs;
pub use read::RecordingEpochs;
pub use spec::{Containment, Epoch, EpochReport, Policy, Window};
pub(crate) use tables::Tables;

/// The epochs table's file name.
pub const EPOCHS: &str = "epochs.npy";

/// The segments table's file name.
pub const SEGMENTS: &str = "segments.npy";

/// The per-recording table's file name.
pub const RECORDINGS: &str = "recordings.npy";

/// The flagged segments' file name.
pub const OUTSIDE: &str = "outside.npy";

/// The report's file name.
pub const REPORT: &str = "report.json";

// Closures hash no source code, so a change to what this module writes for the same spec and recordings must bump
// this, or stale epochs are served; `tests/epochs.rs` pins exact output for each policy and window to catch a change
// that forgot to.
/// The epochs producer's version.
pub const EPOCHS_VERSION: u32 = 8;

// 9: a word or word onset anchor is its own group, no longer grouped under its sentence. A number of its own, so the
// epochs of every other anchor, whose bytes did not move, keep their keys.
/// The epochs producer's version for word and word-onset anchors.
pub const WORD_EPOCHS_VERSION: u32 = 9;

/// The producer version an epochs artifact of `anchor` events is keyed with.
pub(crate) const fn version(anchor: the_ir::EventKind) -> u32 {
  match anchor {
    the_ir::EventKind::Word | the_ir::EventKind::WordOnset => WORD_EPOCHS_VERSION,
    the_ir::EventKind::Sentence | the_ir::EventKind::Fixation | the_ir::EventKind::Trial => EPOCHS_VERSION,
  }
}

/// Columns of the epochs table.
pub mod epoch {
  /// The recording's position in the dataset index.
  pub const RECORDING: usize = 0;
  /// The group event's row in that recording: the anchors' parent, or the anchor itself when it has none or is a word
  /// or word onset (one word of a sentence, not a repeat of it).
  pub const GROUP: usize = 1;
  /// The epoch's first row in the segments table.
  pub const FIRST: usize = 2;
  /// How many segments the epoch has (more than one only under concatenation).
  pub const COUNT: usize = 3;
  /// Total rows (time samples) over its segments.
  pub const ROWS: usize = 4;
  /// The number of columns.
  pub const WIDTH: usize = 5;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["recording", "group", "first", "count", "rows"];
}

/// Columns of the segments table.
pub mod segment {
  /// The anchor event's row in its recording's events table.
  pub const EVENT: usize = 0;
  /// The span it lies in, in the stream's spans table.
  pub const SPAN: usize = 1;
  /// The part holding that span.
  pub const PART: usize = 2;
  /// The first row, counted from the part's start.
  pub const START: usize = 3;
  /// The number of rows.
  pub const ROWS: usize = 4;
  /// The number of columns.
  pub const WIDTH: usize = 5;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["event", "span", "part", "start", "rows"];
}

/// Columns of the per-recording table, one row per recording of the dataset index.
pub mod recording {
  /// The recording's first row in the epochs table.
  pub const FIRST: usize = 0;
  /// How many epochs it has.
  pub const COUNT: usize = 1;
  /// The number of columns.
  pub const WIDTH: usize = 2;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["first", "count"];
}
