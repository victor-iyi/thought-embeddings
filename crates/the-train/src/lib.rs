//! # the-train
//!
//! Trains the thought encoder: symmetric multi-positive InfoNCE with per-anchor length- and task-matched negatives,
//! model selection on named validation subjects (never the held-out one), exact resume, and a run matrix whose runs
//! are store artifacts keyed by recipe, sharing work at the stage level.
//!
//! **Status:** phase 4 of the implementation plan; not built yet. This crate exists now so the workspace's
//! dependency graph, the CLI and the Python package are wired end to end from phase 0. Its only item is
//! [`STATUS`], which `the::CRATES` lists and `the bench` prints.
//!
//! ```
//! let status = the_train::STATUS;
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-train",
  phase: 4,
  built: false,
  summary: "Training: the stratified sampler, runs keyed by recipe and the fold x seed x arm matrix",
};
