//! # zte-verdict
//!
//! Scores embeddings. Every metric carries its basis (gallery, positives, denominator, query set, fit) and its chance
//! level; brain-free floors (length, sub-word pieces, gaze) are computed on the same basis as the score and compared
//! per query; bootstrap and permutation statistics run on every core with a counter-based RNG. It must reproduce the
//! Python implementation's metrics on fixed embeddings before it scores any zte-rs model.
//!
//! **Status:** phase 2 of the implementation plan; not built yet. This crate exists now so the workspace's
//! dependency graph, the CLI and the Python package are wired end to end from phase 0.

use zte_store::CrateStatus;

/// This crate's status.
pub const STATUS: CrateStatus = CrateStatus {
  name: "zte-verdict",
  phase: 2,
  built: false,
  summary: "Evaluation: metrics that carry their basis, brain-free floors and statistics",
};
