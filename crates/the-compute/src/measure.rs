//! Device waits and memory readings: the one module that calls a device's measurement functions.
//!
//! Burn renames these between minor releases, so every caller goes through here and an upgrade touches one file.

use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use crate::device::{Backend, Compute};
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

/// The memory a device states it has, in bytes: CubeCL's capacity for a GPU (on Apple silicon, Metal's recommended
/// working set), `None` for Flex, whose memory is the host's and is not sized here.
///
/// It is the device's whole capacity, not what is free: no backend reports what other processes hold, so a caller
/// subtracts what this process's allocator reserves ([`memory`]) itself.
///
/// # Examples
///
/// [`DeviceIdentity::memory_bytes`](crate::DeviceIdentity::memory_bytes) carries this reading:
///
/// ```
/// use the_compute::{Compute, DeviceSpec, Settings};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let tuning = tempfile::tempdir()?;
/// let compute = Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(tuning.path()))?;
///
/// assert_eq!(compute.identity().memory_bytes, None, "Flex works in the host's memory and states no capacity");
/// # Ok(())
/// # }
/// ```
pub(crate) fn capacity(device: &Device, backend: Backend) -> Option<u64> {
  #[cfg(any(feature = "metal", feature = "cuda", feature = "rocm", feature = "vulkan"))]
  if backend != Backend::Flex
    && let burn_dispatch::DispatchDevice::Cube(cube) = device.as_dispatch()
  {
    return cube.client().properties().memory.max_memory();
  }

  let _ = (device, backend);

  None
}
