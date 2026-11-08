//! # the-telepath
//!
//! Decodes thought embeddings to text through a frozen language model steered by a small trained bridge. Rescoring
//! with PMI and a shared prefix cache is the powered readout; free generation runs against eight controls through
//! the identical decode path and is reported beside the bit budget.
//!
//! **Status:** phase 6 of the implementation plan; not built yet. This crate exists now so the workspace's
//! dependency graph, the CLI and the Python package are wired end to end from phase 0. Its only item is
//! [`STATUS`], which `the::CRATES` lists and `the bench` prints.
//!
//! ```
//! let status = the_telepath::STATUS;
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-telepath",
  phase: 6,
  built: false,
  summary: "Telepath, the decoder: frozen Qwen2.5 steered by a trained bridge, gated by eight controls",
};
