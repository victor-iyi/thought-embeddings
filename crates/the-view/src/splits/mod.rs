//! Splits: which reading units (sentences, trials) train, validate, test or calibrate in each fold, for the
//! within-dataset protocols, with their promises checked from the data.
//!
//! [`Protocol`] lists the protocols and what each fold promises. [`Splits`] reads a built split; its docs say which
//! units take part and list the files of the two artifacts a split is made of: the units of a (dataset, unit kind),
//! shared by every protocol, seed and share, and one small artifact per (spec, units).

mod fold;
mod groups;
mod members;
mod near;
mod open;
mod plans;
mod seeded;
mod spec;
#[cfg(test)]
mod tests;
mod units;

pub use members::{Members, Splits};
pub use near::{MAX_NEAR_CANDIDATES, MAX_NEAR_PAIRS, NEAR_DUPLICATE};
pub use spec::{Fold, GROUP_JOIN, Overlap, Protocol, Role, STIMULI_FOLD, Skipped, Split};
pub(crate) use units::UnitTable;

/// The units table's file name.
pub const UNIT_ROWS: &str = "units.npy";

/// The unit columns' file name.
pub const UNIT_COLUMNS: &str = "unit_columns.npy";

/// The stimuli's file name.
pub const STIMULI: &str = "stimuli.npy";

/// The canonical classes' file name.
pub const CLASSES: &str = "classes.npy";

/// The near-duplicate neighbours' file name.
pub const NEAR: &str = "near.npy";

/// The near-duplicate offsets' file name.
pub const NEAR_OFFSETS: &str = "near_offsets.npy";

/// The subject and task names' file name.
pub const NAMES: &str = "names.json";

/// The fold plans' file name.
pub const PLANS: &str = "plans.npy";

/// The chosen stimuli's file name.
pub const CHOSEN: &str = "chosen.npy";

/// The chosen stimuli's offsets' file name.
pub const CHOSEN_OFFSETS: &str = "chosen_offsets.npy";

/// The held-out groups' file name: every group's subjects, fold after fold (held-out groups only).
pub const GROUPS: &str = "groups.npy";

/// The held-out groups' offsets' file name: fold `f`'s group is `GROUPS[offsets[f]..offsets[f + 1]]`.
pub const GROUP_OFFSETS: &str = "group_offsets.npy";

/// The validation stimuli's file name: rows of the stimuli, sorted (held-out stimuli only, whose one fold they are).
pub const VALIDATING: &str = "validating.npy";

/// The folds' file name.
pub const FOLDS: &str = "folds.json";

/// The skipped folds' file name.
pub const SKIPPED: &str = "skipped.json";

// Closures hash no source code, so a change to what these write must bump them; `tests/splits.rs` pins output.
/// The split units producer's version.
pub const SPLIT_UNITS_VERSION: u32 = 1;

/// The splits producer's version.
pub const SPLITS_VERSION: u32 = 5;

/// Columns of the units table.
pub mod unit_row {
  /// The recording's position in the dataset index.
  pub const RECORDING: usize = 0;
  /// The unit event's row in that recording.
  pub const EVENT: usize = 1;
  /// The number of columns.
  pub const WIDTH: usize = 2;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["recording", "event"];
}

/// Columns of the unit columns table.
pub mod unit_column {
  /// The subject's index into the subject names, or [`NONE`] for an aggregate recording.
  pub const SUBJECT: usize = 0;
  /// The task's index into the task names.
  pub const TASK: usize = 1;
  /// The stimulus's row in the stimuli, or [`NONE`] for a unit without text.
  pub const STIMULUS: usize = 2;
  /// 1 if the unit has an extent in a neural stream, else 0.
  pub const NEURAL: usize = 3;
  /// The number of columns.
  pub const WIDTH: usize = 4;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["subject", "task", "stimulus", "neural"];
  /// No subject, or no stimulus.
  pub const NONE: u32 = u32::MAX;
}
