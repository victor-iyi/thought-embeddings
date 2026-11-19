//! Device waits and memory readings: the one module that calls a device's measurement functions.
//!
//! Burn renames these between minor releases, so every caller goes through here and an upgrade touches one file.

use serde::{Deserialize, Serialize};

use crate::device::Compute;
use crate::error::ComputeError;

/// What a device's allocator holds, as its backend reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceMemory {
  /// Bytes the live allocations use.
  pub in_use: u64,
  /// Bytes reserved on the device: at least `in_use`, plus pages kept for reuse.
  pub reserved: u64,
  /// Live allocations.
  pub allocations: u64,
}

/// Waits until every operation queued on the device has finished, so a time taken next includes them.
///
/// # Errors
///
/// [`ComputeError::Execution`] if a queued operation failed.
pub fn sync(compute: &Compute) -> Result<(), ComputeError> {
  compute.device().sync()?;

  Ok(())
}

/// What the device's allocator holds now; `None` on a backend that does not report it (Flex).
#[must_use]
pub fn memory(compute: &Compute) -> Option<DeviceMemory> {
  compute.device().memory_pool_usage().map(|usage| DeviceMemory {
    in_use: usage.bytes_in_use,
    reserved: usage.bytes_reserved,
    allocations: usage.number_allocs,
  })
}

/// Asks the device's allocator to give back the memory it holds for reuse; a worker calls it between runs.
pub fn cleanup(compute: &Compute) {
  compute.device().memory_cleanup();
}
