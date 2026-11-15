//! # the-nn
//!
//! The models, defined on Burn. A device selects the backend, not a type parameter.
//!
//! - The thought encoder: a per-sample NaN mask, a spherical-harmonic electrode basis, a stride-4 temporal stem, a
//!   masked rotary temporal transformer, and a word transformer over packed indices.
//! - The Python-equivalent arm.
//! - A native Qwen2.5-0.5B.
//! - The Telepath bridge.
//!
//! Parameter counts and FLOPs come from a closed form per module.
//!
//! **Status:** not built yet; phase 3 builds it. The crate exists now so that the workspace's dependency graph, the
//! CLI and the Python package are wired end to end from phase 0. Its only item is [`STATUS`], which `the::CRATES`
//! lists and `the bench` prints.
//!
//! # Examples
//!
//! ```
//! let status = the_nn::STATUS;
//!
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-nn",
  phase: 3,
  built: false,
  summary: "Model definitions on Burn: the thought encoder, Qwen2.5 and Telepath's bridge",
};
