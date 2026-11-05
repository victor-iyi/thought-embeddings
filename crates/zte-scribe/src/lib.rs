//! # zte-scribe
//!
//! Decodes thought embeddings to text through a frozen language model steered by a small trained bridge. Rescoring
//! with PMI and a shared prefix cache is the powered readout; free generation runs against eight controls through
//! the identical decode path and is reported beside the bit budget.
//!
//! **Status:** phase 6 of the implementation plan; not built yet. This crate exists now so the workspace's
//! dependency graph, the CLI and the Python package are wired end to end from phase 0.

use zte_store::CrateStatus;

/// This crate's status.
pub const STATUS: CrateStatus = CrateStatus {
  name: "zte-scribe",
  phase: 6,
  built: false,
  summary: "Scribe, the decoder: frozen Qwen2.5 steered by a trained bridge, gated by eight controls",
};
