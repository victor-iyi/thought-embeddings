//! # the-nn
//!
//! The models, defined on Burn. A device selects the backend, not a type parameter.
//!
//! - The thought encoder: a per-sample NaN mask, a spherical-harmonic electrode basis, a stride-4 temporal stem, a
//!   masked rotary temporal transformer, and a word transformer over packed indices.
//! - The windowed model: one fixed window per word slot.
//! - A native Qwen2.5-0.5B.
//! - The Telepath bridge.
//!
//! Parameter counts and FLOPs come from a closed form per module.
//!
//! **Status:** not built yet; phase 3 builds it. The crate exists now so that the workspace's dependency graph, the
//! CLI and the Python package are wired end to end from phase 0. `the::CRATES` lists its [`STATUS`] and `the bench`
//! prints it.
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

pub mod batch;
pub mod blocks;
pub mod config;
pub mod cost;
pub mod dropout;
pub mod encoder;
pub mod error;
pub mod harmonics;
pub mod init;
pub mod model;
pub mod onnx;
pub mod precision;
pub mod weights;
pub mod windowed;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-nn",
  phase: 3,
  built: false,
  summary: "Model definitions on Burn: the thought encoder, Qwen2.5 and Telepath's bridge",
};
