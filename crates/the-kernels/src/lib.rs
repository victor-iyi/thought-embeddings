//! # the-kernels
//!
//! Holds custom compute kernels (CubeCL, compiled for CUDA, ROCm, Metal, Vulkan and CPU). The plan builds the
//! encoder on Burn's stock operations first; a kernel lands here only when the phase-3 profile shows the stock
//! operation it replaces dominating a step, and it is tested against an fp64 reference.
//!
//! **Status:** phase 3 of the implementation plan; not built yet. This crate exists now so the workspace's
//! dependency graph, the CLI and the Python package are wired end to end from phase 0. Its only item is
//! [`STATUS`], which `the::CRATES` lists and `the bench` prints.
//!
//! ```
//! let status = the_kernels::STATUS;
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-kernels",
  phase: 3,
  built: false,
  summary: "Custom CubeCL kernels, written only where a profile shows stock operations dominate",
};
