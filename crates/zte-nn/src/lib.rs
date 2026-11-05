//! # zte-nn
//!
//! Defines the models on Burn 0.22, where a device rather than a type parameter selects the backend: the thought
//! encoder (per-sample NaN mask, spherical-harmonic electrode basis, stride-4 temporal stem, masked rotary temporal
//! transformer, word transformer over packed indices), the Python-equivalent arm, a native Qwen2.5-0.5B and the
//! Scribe bridge. Parameter counts and FLOPs come from a closed form per module.
//!
//! **Status:** phase 3 of the implementation plan; not built yet. This crate exists now so the workspace's
//! dependency graph, the CLI and the Python package are wired end to end from phase 0.

use zte_store::CrateStatus;

/// This crate's status.
pub const STATUS: CrateStatus = CrateStatus {
  name: "zte-nn",
  phase: 3,
  built: false,
  summary: "Model definitions on Burn: the thought encoder, Qwen2.5 and Scribe's bridge",
};
