//! # the-verdict
//!
//! Scores embeddings.
//!
//! - Every metric carries its basis (gallery, positives, denominator, query set, fit) and its chance level.
//! - Brain-free floors (length, sub-word pieces, gaze) are computed on the same basis as the score, and compared
//!   per query.
//! - Bootstrap and permutation statistics run on every core, with a counter-based RNG.
//!
//! It must reproduce the Python implementation's metrics on fixed embeddings before it scores any
//! thought-embeddings model.
//!
//! **Status:** not built yet; phase 2 builds it. The crate exists now so that the workspace's dependency graph, the
//! CLI and the Python package are wired end to end from phase 0. Its only item is [`STATUS`], which `the::CRATES`
//! lists and `the bench` prints.
//!
//! # Examples
//!
//! ```
//! let status = the_verdict::STATUS;
//!
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-verdict",
  phase: 2,
  built: false,
  summary: "Evaluation: metrics that carry their basis, brain-free floors and statistics",
};
