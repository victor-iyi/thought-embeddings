//! The fixtures themselves, a file per family: `trials`, `reading`, `blocks`, `dropouts`, `readers` and `cohort`.
//!
//! They sit one level below `testing` so that no module of `testing` shares a name with a function it exports; a doc
//! link to such a name would be ambiguous.

mod blocks;
mod cohort;
mod dropouts;
mod readers;
mod reading;
mod trials;

pub use blocks::blocks;
pub use cohort::{CohortSize, cohort};
pub use dropouts::dropouts;
pub use readers::{cap_readers, odd_readers, partial_readers, readers, shifted_readers, sparse_readers};
pub use reading::{bad_channel, cap_reading, cap_reading_cohort, reading, reading_cohort};
pub use trials::{LONG_GAP, LONG_ROWS, cap_trial_cohort, long_trials, trial_cohort, trials};
