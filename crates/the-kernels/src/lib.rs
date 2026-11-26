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

pub mod harness;
pub mod oracle;
