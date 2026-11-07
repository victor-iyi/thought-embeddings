//! # zte-lens
//!
//! Walks one reading through a checkpoint and reports word and channel saliency, the encoder's attention and the
//! latency profile as JSON, with every description of the checkpoint read from the checkpoint itself.
//!
//! **Status:** phase 7 of the implementation plan; not built yet. This crate exists now so the workspace's
//! dependency graph, the CLI and the Python package are wired end to end from phase 0.

use zte_store::CrateStatus;

/// This crate's status.
pub const STATUS: CrateStatus = CrateStatus {
  name: "zte-lens",
  phase: 7,
  built: false,
  summary: "Lens: saliency, attention and latency read-outs for one reading",
};
