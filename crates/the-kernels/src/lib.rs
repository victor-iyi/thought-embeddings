//! # the-kernels
//!
//! Custom compute kernels, written in CubeCL and compiled for CUDA, ROCm, Metal, Vulkan and the CPU.
//!
//! The encoder is built on Burn's stock operations first. A kernel lands here only when a profile taken in phase 3
//! shows that the stock operation it replaces dominates a step. Each kernel is tested against an fp64 reference.
//!
//! Two parts exist now, both plain Rust with no tensor library:
//!
//! - [`oracle`]: an `f64` reference of every operation the models use, each counting its multiply-adds. The model
//!   tests hold the modules to it, and the closed-form costs to its counters.
//! - [`harness`]: the checks a custom kernel must pass, its forward against the oracle and its backward against
//!   central finite differences.
//!
//! **Status:** not built yet; phase 3 builds it. The crate exists now so that the workspace's dependency graph, the
//! CLI and the Python package are wired end to end from phase 0. `the::CRATES` lists its [`STATUS`] and `the bench`
//! prints it.
//!
//! # Examples
//!
//! ```
//! let status = the_kernels::STATUS;
//!
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

pub mod harness;
pub mod oracle;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-kernels",
  phase: 3,
  built: false,
  summary: "Custom CubeCL kernels, written only where a profile shows stock operations dominate",
};
