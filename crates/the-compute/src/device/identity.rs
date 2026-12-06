//! What a device is, read from the device and the host: `DeviceId`, `DeviceIdentity` and its fingerprint.

use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use burn::tensor::Device;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use the_store::Hex;

use super::{Backend, choices};
use crate::error::ComputeError;
use crate::numerics::{BURN_VERSION, CUBECL_VERSION};
use crate::precision::FloatKind;

/// One device of one backend: written and read as `backend:index`, as in `metal:0`.
///
/// # Examples
///
/// ```
/// use the_compute::{Backend, DeviceId};
///
/// let id: DeviceId = "cuda:1".parse()?;
/// assert_eq!(id, DeviceId::new(Backend::Cuda, 1));
/// assert_eq!(id.to_string(), "cuda:1");
/// assert!("cuda".parse::<DeviceId>().is_err(), "an id always names its index");
/// # Ok::<(), the_compute::ComputeError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId {
  /// The backend.
  pub backend: Backend,
  /// The device's index among that backend's devices on this machine.
  pub index: u32,
}

impl DeviceId {
  /// Device `index` of `backend`.
  #[must_use]
  pub const fn new(backend: Backend, index: u32) -> Self {
    Self { backend, index }
  }
}

impl fmt::Display for DeviceId {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    // Padding needs the whole text; without it, the two parts are written as they are, with no allocation.
    if f.width().is_some() || f.precision().is_some() {
      f.pad(&format!("{}:{}", self.backend, self.index))
    } else {
      write!(f, "{}:{}", self.backend, self.index)
    }
  }
}

impl FromStr for DeviceId {
  type Err = ComputeError;

  /// Parses `backend:index` exactly; the error lists the choices.
  fn from_str(text: &str) -> Result<Self, Self::Err> {
    let (name, index) = text.split_once(':').ok_or_else(|| choices(text))?;
    let backend = Backend::from_name(name).ok_or_else(|| choices(text))?;
    let index = index.parse().map_err(|_| choices(text))?;

    Ok(Self::new(backend, index))
  }
}

impl Serialize for DeviceId {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(self)
  }
}

impl<'de> Deserialize<'de> for DeviceId {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    /// Reads the text form.
    struct Text;

    impl serde::de::Visitor<'_> for Text {
      type Value = DeviceId;

      fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a device id such as `metal:0`")
      }

      fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<DeviceId, E> {
        text.parse().map_err(E::custom)
      }
    }

    deserializer.deserialize_str(Text)
  }
}

/// What a device is, read from the device; goes into every run's first event and every state card.
///
/// Its serde form also writes the id's `backend` and `index` as fields of their own, after `id`, as every event
/// written so far has them; a read refuses a record whose fields disagree with its id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceIdentity {
  /// The device as a spec names it: `metal:0`.
  pub id: DeviceId,
  /// The device's own name (`Apple M5`), or the host's CPU architecture for Flex.
  pub name: String,
  /// The device's memory in bytes, as CubeCL states it for a GPU; `None` for Flex, which uses the host's.
  pub memory_bytes: Option<u64>,
  /// Whether the device works in the host's memory (Apple GPUs, the CPU), so an upload is a copy within RAM.
  pub unified_memory: bool,
  /// The driver or kernel target, where the backend reports one (CubeCL's compilation target on a GPU).
  pub driver: Option<String>,
  /// The float types the device computes in, as `supports_dtype` reports them.
  pub floats: Vec<FloatKind>,
  /// BLAKE3 of backend, adapter, driver, OS version, and the Burn and CubeCL versions; written as 64 hex digits.
  pub fingerprint: Hex<32>,
}

/// A [`DeviceIdentity`] as it is written, borrowed: the field order of every record so far.
#[derive(Serialize)]
struct Written<'a> {
  /// The id.
  id: DeviceId,
  /// The id's backend, again.
  backend: Backend,
  /// The id's index, again.
  index: u32,
  /// The device's name.
  name: &'a str,
  /// Its memory.
  memory_bytes: Option<u64>,
  /// Whether its memory is the host's.
  unified_memory: bool,
  /// Its driver.
  driver: Option<&'a str>,
  /// Its float types.
  floats: &'a [FloatKind],
  /// Its fingerprint.
  fingerprint: Hex<32>,
}

/// A [`DeviceIdentity`] as it is read.
#[derive(Deserialize)]
struct Read {
  /// The id.
  id: DeviceId,
  /// The id's backend, again.
  backend: Backend,
  /// The id's index, again.
  index: u32,
  /// The device's name.
  name: String,
  /// Its memory.
  memory_bytes: Option<u64>,
  /// Whether its memory is the host's.
  unified_memory: bool,
  /// Its driver.
  driver: Option<String>,
  /// Its float types.
  floats: Vec<FloatKind>,
  /// Its fingerprint.
  fingerprint: Hex<32>,
}

impl Serialize for DeviceIdentity {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    Written {
      id: self.id,
      backend: self.id.backend,
      index: self.id.index,
      name: &self.name,
      memory_bytes: self.memory_bytes,
      unified_memory: self.unified_memory,
      driver: self.driver.as_deref(),
      floats: &self.floats,
      fingerprint: self.fingerprint,
    }
    .serialize(serializer)
  }
}

impl<'de> Deserialize<'de> for DeviceIdentity {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    let read = Read::deserialize(deserializer)?;

    if DeviceId::new(read.backend, read.index) != read.id {
      return Err(serde::de::Error::custom(format!(
        "device `{}` is recorded with backend `{}` and index {}",
        read.id, read.backend, read.index
      )));
    }

    Ok(Self {
      id: read.id,
      name: read.name,
      memory_bytes: read.memory_bytes,
      unified_memory: read.unified_memory,
      driver: read.driver,
      floats: read.floats,
      fingerprint: read.fingerprint,
    })
  }
}

/// Reads what `device`, the device `id` names, is.
pub(super) fn identify(device: &Device, id: DeviceId) -> DeviceIdentity {
  let backend = id.backend;
  let floats = FloatKind::ALL
    .into_iter()
    .filter(|kind| device.supports_dtype(kind.dtype()))
    .collect();

  let (name, driver) = describe(device, backend);
  let memory_bytes = crate::measure::capacity(device, backend);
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
  let fingerprint = digest_parts("thought-embeddings device fingerprint v1", &parts).into();

  DeviceIdentity {
    id,
    name,
    memory_bytes,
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
