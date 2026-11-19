//! What a device is, read from the device and the host: `DeviceIdentity` and its fingerprint.

use std::sync::OnceLock;

use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use super::Backend;
use crate::numerics::{BURN_VERSION, CUBECL_VERSION};
use crate::precision::FloatKind;

/// What a device is, read from the device; goes into every run's first event and every state card.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceIdentity {
  /// The device as a spec names it: `metal:0`.
  pub id: String,
  /// Its backend.
  pub backend: Backend,
  /// Its index among the backend's devices on this machine.
  pub index: u32,
  /// The device's own name (`Apple M5`), or the host's CPU architecture for Flex.
  pub name: String,
  /// The device's memory in bytes, where the backend reports it.
  pub memory_bytes: Option<u64>,
  /// Whether the device works in the host's memory (Apple GPUs, the CPU), so an upload is a copy within RAM.
  pub unified_memory: bool,
  /// The driver or kernel target, where the backend reports one (CubeCL's compilation target on a GPU).
  pub driver: Option<String>,
  /// The float types the device computes in, as `supports_dtype` reports them.
  pub floats: Vec<FloatKind>,
  /// BLAKE3 of backend, adapter, driver, OS version, and the Burn and CubeCL versions, as 64 hex digits.
  pub fingerprint: String,
}

/// Reads what `device`, device `index` of `backend`, is.
pub(super) fn identify(device: &Device, backend: Backend, index: u32) -> DeviceIdentity {
  let floats = FloatKind::ALL
    .into_iter()
    .filter(|kind| device.supports_dtype(kind.dtype()))
    .collect();

  let (name, driver) = describe(device, backend);
  let unified_memory = match backend {
    Backend::Flex => true,
    Backend::Metal => cfg!(all(target_os = "macos", target_arch = "aarch64")),
    Backend::Cuda | Backend::Rocm | Backend::Vulkan => false,
  };

  let parts = [
    backend.name(),
    &name,
    driver.as_deref().unwrap_or_default(),
    std::env::consts::OS,
    std::env::consts::ARCH,
    os_version(),
    BURN_VERSION,
    CUBECL_VERSION,
  ];
  let fingerprint = digest_parts("thought-embeddings 2026-11 device fingerprint", &parts)
    .to_hex()
    .to_string();

  DeviceIdentity {
    id: format!("{backend}:{index}"),
    backend,
    index,
    name,
    memory_bytes: None,
    unified_memory,
    driver,
    floats,
    fingerprint,
  }
}

/// The device's name and driver: from CubeCL for a GPU, from the host for Flex.
fn describe(device: &Device, backend: Backend) -> (String, Option<String>) {
  #[cfg(any(feature = "metal", feature = "cuda", feature = "rocm", feature = "vulkan"))]
  if backend != Backend::Flex
    && let Some(identity) = device.identity()
  {
    return (identity.name, Some(identity.fingerprint));
  }

  let _ = (device, backend);

  (format!("{} CPU", std::env::consts::ARCH), None)
}

/// BLAKE3, in the key-derivation mode under `context`, of `parts`, each prefixed with its length.
pub(crate) fn digest_parts(context: &str, parts: &[&str]) -> blake3::Hash {
  let mut hasher = blake3::Hasher::new_derive_key(context);

  for part in parts {
    hasher.update(&(part.len() as u64).to_le_bytes());
    hasher.update(part.as_bytes());
  }

  hasher.finalize()
}

/// The operating system's release, read once: macOS's product version and build, Linux's kernel release, or
/// `unknown`.
///
/// On macOS the GPU driver ships with the system, so the build number names the Metal driver too.
pub(crate) fn os_version() -> &'static str {
  static VERSION: OnceLock<String> = OnceLock::new();

  VERSION.get_or_init(|| read_os_version().unwrap_or_else(|| "unknown".to_owned()))
}

/// macOS: `ProductVersion (ProductBuildVersion)` from the system's version file.
#[cfg(target_os = "macos")]
fn read_os_version() -> Option<String> {
  let plist = std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist").ok()?;
  let value = |key: &str| {
    let after = plist.split_once(&format!("<key>{key}</key>"))?.1;
    let start = after.split_once("<string>")?.1;

    start.split_once("</string>").map(|(value, _)| value.trim().to_owned())
  };

  Some(format!(
    "{} ({})",
    value("ProductVersion")?,
    value("ProductBuildVersion")?
  ))
}

/// Linux: the kernel release.
#[cfg(target_os = "linux")]
fn read_os_version() -> Option<String> {
  std::fs::read_to_string("/proc/sys/kernel/osrelease")
    .ok()
    .map(|release| release.trim().to_owned())
}

/// Elsewhere nothing is read.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn read_os_version() -> Option<String> {
  None
}
