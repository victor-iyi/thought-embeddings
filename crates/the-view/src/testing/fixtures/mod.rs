//! The fixtures themselves, a file per family: `trials`, `reading`, `blocks`, `dropouts`, `readers`, `cohort` and
//! `listening`.
//!
//! They sit one level below `testing` so that no module of `testing` shares a name with a function it exports; a doc
//! link to such a name would be ambiguous.

mod blocks;
mod cohort;
mod dropouts;
mod listening;
mod readers;
mod reading;
mod trials;

pub use blocks::blocks;
pub use cohort::{CohortSize, cohort};
pub use dropouts::dropouts;
pub use listening::{ONSET_ROWS, listening};
pub use readers::{cap_readers, odd_readers, partial_readers, readers, shifted_readers, sparse_readers};
pub use reading::{bad_channel, cap_reading, cap_reading_cohort, cap_reading_cohort_of, reading, reading_cohort};
pub use trials::{
  LONG_GAP, LONG_ROWS, TONES_HZ, TONES_OFFSET, cap_trial_cohort, long_trials, tones, trial_cohort, trials,
};
