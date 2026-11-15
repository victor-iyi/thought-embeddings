//! # the-train
//!
//! Trains the thought encoder.
//!
//! - The loss is a symmetric multi-positive InfoNCE. Each anchor's negatives are matched to it in length and task.
//! - Model selection reads named validation subjects, never the held-out one.
//! - A stopped run resumes exactly.
//! - The runs of a run matrix are store artifacts keyed by recipe, so they share work at the stage level.
//!
//! **Status:** not built yet; phase 4 builds it. The crate exists now so that the workspace's dependency graph, the
//! CLI and the Python package are wired end to end from phase 0. Its only item is [`STATUS`], which `the::CRATES`
//! lists and `the bench` prints.
//!
//! # Examples
//!
//! ```
//! let status = the_train::STATUS;
//!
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
