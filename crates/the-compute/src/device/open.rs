//! Opening a backend's devices with Burn's explicit constructors, never `Device::default()`.

use burn::tensor::Device;

use super::Backend;
use crate::error::ComputeError;

/// Device `index` of `backend`, if this binary holds the backend and the machine has the device.
pub(super) fn open(backend: Backend, index: u32) -> Result<Device, ComputeError> {
  if !backend.is_built() {
    return Err(ComputeError::NotCompiled {
      backend,
      feature: backend.feature().unwrap_or_default(),
    });
  }

  let listed = list(backend);
  let count = listed.len();

  usize::try_from(index)
    .ok()
    .and_then(|index| listed.into_iter().nth(index))
    .ok_or_else(|| {
      ComputeError::NoDevice(format!(
        "{backend}:{index}: this machine has {count} {backend} device(s)"
      ))
    })
}

/// Every device of `backend` on this machine, in the backend's own order; empty when the backend is not compiled in.
pub(super) fn list(backend: Backend) -> Vec<Device> {
  match backend {
    Backend::Flex => vec![Device::flex()],
    #[cfg(feature = "metal")]
    Backend::Metal => Device::enumerate(burn::tensor::DeviceType::Metal).into_vec(),
    #[cfg(feature = "cuda")]
    Backend::Cuda => Device::enumerate(burn::tensor::DeviceType::Cuda).into_vec(),
    #[cfg(feature = "rocm")]
    Backend::Rocm => Device::enumerate(burn::tensor::DeviceType::Rocm).into_vec(),
    #[cfg(feature = "vulkan")]
    Backend::Vulkan => Device::enumerate(burn::tensor::DeviceType::Vulkan).into_vec(),
    #[cfg(not(all(feature = "metal", feature = "cuda", feature = "rocm", feature = "vulkan")))]
    _ => Vec::new(),
  }
}
