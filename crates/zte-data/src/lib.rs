//! # zte-data
//!
//! Turns the canonical store into what a consumer needs, each result cached as its own artifact: fixation and
//! onset epochs, segment policies, the three presence masks (EEG present, band power finite, raw non-empty),
//! leave-one-subject-out splits with named validation subjects, fitted transforms typed by the frame they were fitted
//! in, the length- and task-stratified sampler, and packed batches gathered on every core.
//!
//! **Status:** phase 2 of the implementation plan; not built yet. This crate exists now so the workspace's
//! dependency graph, the CLI and the Python package are wired end to end from phase 0.

use zte_store::CrateStatus;

/// This crate's status.
pub const STATUS: CrateStatus = CrateStatus {
  name: "zte-data",
  phase: 2,
  built: false,
  summary: "Views over the canonical store: epochs, masks, splits, fits and packed batches",
};
