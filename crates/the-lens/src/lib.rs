//! # the-lens
//!
//! Walks one reading through a checkpoint and reports, as JSON, the word and channel saliency, the encoder's
//! attention and the latency profile. Every description of the checkpoint is read from the checkpoint itself.
//!
//! **Status:** not built yet; phase 7 builds it. The crate exists now so that the workspace's dependency graph, the
//! CLI and the Python package are wired end to end from phase 0. Its only item is [`STATUS`], which `the::CRATES`
//! lists and `the bench` prints.
//!
//! # Examples
//!
//! ```
//! let status = the_lens::STATUS;
//!
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-lens",
  phase: 7,
  built: false,
  summary: "Lens: saliency, attention and latency read-outs for one reading",
};
