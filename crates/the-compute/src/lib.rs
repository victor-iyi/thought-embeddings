//! # the-compute
//!
//! The one place that names a Burn backend: which device a run uses, how it is set up, at what precision, and how
//! its time and memory are measured. Everything above it asks this crate for a device and never names Flex, Metal or
//! CUDA itself.
//!
//! - [`device`]: device names (`auto`, `flex`, `metal`, `cuda:1`), [`Compute`] (the resolved device) and what it is.
//! - [`runtime`]: [`init`], which sets CubeCL up from code before the first device, with its caches in the store.
//! - [`precision`]: [`Precision`] and the plan a device makes of it; only `f32` is enabled.
//! - [`counter`]: the stateless draws everything random is made of.
//! - [`ops`]: the only full reduction and index builder model code may use.
//! - [`measure`]: device waits and memory readings.
//! - [`numerics`]: [`NUMERICS_EPOCH`], which keys trained artifacts.
//!
//! **Status:** written; phase 3's gate, which flips [`STATUS`], has not passed yet. `the::CRATES` lists its
//! [`STATUS`] and `the bench` prints it.
//!
//! # Examples
//!
//! ```
//! use the_compute::{Compute, Precision, Settings};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let tuning = tempfile::tempdir()?;
//! let compute = Compute::resolve(Some("flex"), &Settings::in_dir(tuning.path()))?;
//!
//! assert!(compute.plan(Precision::F32).is_ok());
//! assert!(compute.plan(Precision::F16).is_err(), "reduced precisions are refused in this phase");
//! assert_eq!(the_compute::STATUS.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! # Ok(())
//! # }
//! ```

use the_store::CrateStatus;

pub mod counter;
pub mod device;
pub mod error;
pub mod measure;
pub mod numerics;
pub mod ops;
pub mod precision;
pub mod runtime;

/// The tensor library every crate here links, re-exported so a host names its types (`Tensor`, `TensorData`,
/// `Device`, ...) at the workspace's pinned version without a dependency of its own.
pub use burn;
pub use device::{BUILT, Backend, Compute, DeviceIdentity, DeviceSpec, devices};
pub use error::ComputeError;
pub use measure::DeviceMemory;
pub use numerics::NUMERICS_EPOCH;
pub use precision::{FloatKind, Precision, PrecisionPlan};
pub use runtime::{Autotune, Settings, TuningReport, init, tuning_report};

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-compute",
  phase: 3,
  built: false,
  summary: "Devices, backend settings, precision, counters and measurement: the one place that names a Burn backend",
};
