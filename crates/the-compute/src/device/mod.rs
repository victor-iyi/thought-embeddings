//! Device names, their parsing, and the choice of a backend: `DeviceSpec` and `Compute`.
//!
//! Burn has no backend type parameter: a `Device` value picks the backend at run time, so one binary holds every
//! backend its features compiled in and a string picks one. `Compute` is the only way this workspace gets a device;
//! it never calls `Device::default()`, which reads `BURN_DEVICE` from the environment.

mod identity;
mod open;

use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use burn::tensor::Device;
use serde::{Deserialize, Serialize};
use the_store::{Cancel, Key};

use crate::error::ComputeError;
use crate::precision::{self, Precision, PrecisionPlan};
use crate::runtime::{self, Settings, TuningReport};

pub use identity::DeviceIdentity;
pub(crate) use identity::{digest_parts, os_version};

/// The backends a build can hold; a closed set, so the CLI and Python list the same names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
  /// Burn's pure-Rust CPU backend: builds offline, runs in CI, always compiled in.
  Flex,
  /// Apple GPUs, through wgpu with native MSL.
  Metal,
  /// NVIDIA GPUs.
  Cuda,
  /// AMD GPUs, through HIP.
  Rocm,
  /// Any Vulkan GPU, through wgpu with SPIR-V.
  Vulkan,
}

impl Backend {
  /// Every backend, compiled in or not.
  pub const ALL: [Self; 5] = [Self::Flex, Self::Metal, Self::Cuda, Self::Rocm, Self::Vulkan];

  /// The name a device spec uses: `flex`, `metal`, `cuda`, `rocm`, `vulkan`.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Flex => "flex",
      Self::Metal => "metal",
      Self::Cuda => "cuda",
      Self::Rocm => "rocm",
      Self::Vulkan => "vulkan",
    }
  }

  /// The cargo feature of `the-compute` that compiles this backend in; `None` for Flex, which is always there.
  #[must_use]
  pub const fn feature(self) -> Option<&'static str> {
    match self {
      Self::Flex => None,
      Self::Metal => Some("metal"),
      Self::Cuda => Some("cuda"),
      Self::Rocm => Some("rocm"),
      Self::Vulkan => Some("vulkan"),
    }
  }

  /// Whether this binary holds the backend.
  #[must_use]
  pub fn is_built(self) -> bool {
    BUILT.contains(&self)
  }
}

impl fmt::Display for Backend {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.name())
  }
}

/// Backends compiled into this binary, in the order `auto` tries them: `cuda`, `metal`, `rocm`, `vulkan`, `flex`.
pub const BUILT: &[Backend] = &[
  #[cfg(feature = "cuda")]
  Backend::Cuda,
  #[cfg(feature = "metal")]
  Backend::Metal,
  #[cfg(feature = "rocm")]
  Backend::Rocm,
  #[cfg(feature = "vulkan")]
  Backend::Vulkan,
  Backend::Flex,
];

/// A device as the user names it: `auto`, `flex`, `metal`, `cuda`, `cuda:1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceSpec {
  /// The first backend of [`BUILT`] that reports a device.
  Auto,
  /// One backend's device by index; a name without an index means index 0.
  Named {
    /// The backend.
    backend: Backend,
    /// The device's index among that backend's devices on this machine.
    index: u32,
  },
}

impl FromStr for DeviceSpec {
  type Err = ComputeError;

  /// Parses a device name; the error lists the choices.
  fn from_str(text: &str) -> Result<Self, Self::Err> {
    let text = text.trim();

    if text == "auto" {
      return Ok(Self::Auto);
    }

    let (name, index) = text
      .split_once(':')
      .map_or((text, None), |(name, index)| (name, Some(index)));
    let backend = Backend::ALL
      .into_iter()
      .find(|backend| backend.name() == name)
      .ok_or_else(|| choices(text))?;
    let index = match index {
      None => 0,
      Some(index) => index.parse().map_err(|_| choices(text))?,
    };

    Ok(Self::Named { backend, index })
  }
}

impl fmt::Display for DeviceSpec {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Auto => f.write_str("auto"),
      Self::Named { backend, index } => write!(f, "{backend}:{index}"),
    }
  }
}

/// The error for a device name that does not parse, listing every choice.
fn choices(text: &str) -> ComputeError {
  let names: Vec<&str> = Backend::ALL.iter().map(|backend| backend.name()).collect();

  ComputeError::Spec(format!(
    "unknown device `{text}`: choose one of auto, {}, each backend with an optional `:INDEX` (as in cuda:1)",
    names.join(", ")
  ))
}

/// A resolved device. The only way to get a Burn `Device` in this workspace.
#[derive(Clone, Debug)]
pub struct Compute {
  /// The device, without autodiff.
  device: Device,
  /// What the device is, read from it once.
  identity: Arc<DeviceIdentity>,
  /// The runtime settings the device was resolved under.
  settings: Arc<Settings>,
}

impl Compute {
  /// Resolves a spec; `None` reads `THE_DEVICE` through `the_store::env_var`, then falls back to `auto`.
  ///
  /// Sets the runtime up first ([`init`](crate::init) with `settings`), so no device is ever opened under a
  /// configuration read from files or the environment. The choice is logged.
  ///
  /// # Errors
  ///
  /// [`ComputeError::Spec`] for a name that does not parse, [`ComputeError::NotCompiled`] for a backend this binary
  /// lacks (there is no silent fall to the CPU), [`ComputeError::NoDevice`] for an index the machine does not have,
  /// and the errors of [`init`](crate::init).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_compute::{Backend, Compute, Settings};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let tuning = tempfile::tempdir()?;
  /// let compute = Compute::resolve(Some("flex"), &Settings::in_dir(tuning.path()))?;
  ///
  /// assert_eq!(compute.identity().backend, Backend::Flex);
  /// assert_eq!(compute.identity().id, "flex:0");
  /// # Ok(())
  /// # }
  /// ```
  pub fn resolve(spec: Option<&str>, settings: &Settings) -> Result<Self, ComputeError> {
    runtime::init(settings)?;

    let text = match spec {
      Some(spec) => spec.to_owned(),
      None => match the_store::env_var("THE_DEVICE") {
        Some(value) => value.into_string().map_err(|value| choices(&value.to_string_lossy()))?,
        None => "auto".to_owned(),
      },
    };

    let (backend, index, device) = match text.parse()? {
      DeviceSpec::Auto => auto()?,
      DeviceSpec::Named { backend, index } => (backend, index, open::open(backend, index)?),
    };

    let identity = identity::identify(&device, backend, index);
    tracing::info!(requested = %text, device = %identity.id, name = %identity.name, "device resolved");

    Ok(Self {
      device,
      identity: Arc::new(identity),
      settings: Arc::new(settings.clone()),
    })
  }

  /// What the device is.
  #[must_use]
  pub fn identity(&self) -> &DeviceIdentity {
    &self.identity
  }

  /// The device for inference: tensors made on it record no graph.
  #[must_use]
  pub fn device(&self) -> &Device {
    &self.device
  }

  /// The same device with autodiff, for training.
  #[must_use]
  pub fn training(&self) -> Device {
    self.device.clone().autodiff()
  }

  /// The runtime settings this device was resolved under.
  #[must_use]
  pub fn settings(&self) -> &Settings {
    &self.settings
  }

  /// What this device will run for `wanted`: `f32` is planned; `f16` and `bf16` are refused in this phase.
  ///
  /// # Errors
  ///
  /// [`ComputeError::PrecisionGate`] for a reduced precision, with what it still lacks in the message.
  pub fn plan(&self, wanted: Precision) -> Result<PrecisionPlan, ComputeError> {
    precision::plan(wanted, &self.identity.id)
  }

  /// BLAKE3 of the tuning state as it stands (each file's name, size and bytes), for the run's first event, every
  /// state card and every resume event.
  ///
  /// CubeCL writes this state as it runs, so it is not an artifact; the digest is its trace. A build without a GPU
  /// backend keeps no state, and its digest is that of no files.
  ///
  /// # Errors
  ///
  /// [`ComputeError::Io`] if a tuning file cannot be read, and [`ComputeError::Store`] holding
  /// [`the_store::StoreError::Cancelled`] when `cancel` fires between files.
  pub fn tuning_digest(&self, cancel: &Cancel) -> Result<Key, ComputeError> {
    runtime::digest(&runtime::tuning_dir(&self.settings), cancel)
  }

  /// What the tuning state of this device holds, as a host shows it: the folder, its files and bytes, when it was
  /// last written, and the same digest as [`Compute::tuning_digest`]. A device with no state yet reports no files
  /// ([`TuningReport::has_state`] is false).
  ///
  /// # Errors
  ///
  /// [`ComputeError::Io`] if a tuning file cannot be listed, measured or read; [`ComputeError::Store`] holding
  /// [`the_store::StoreError::Cancelled`] when `cancel` fires.
  pub fn tuning_report(&self, cancel: &Cancel) -> Result<TuningReport, ComputeError> {
    runtime::tuning_report(&self.settings, cancel)
  }
}

/// The first backend of [`BUILT`] that reports a device, with its device 0.
fn auto() -> Result<(Backend, u32, Device), ComputeError> {
  for &backend in BUILT {
    match open::open(backend, 0) {
      Ok(device) => return Ok((backend, 0, device)),
      Err(error) => tracing::debug!(%backend, %error, "auto: backend reports no device"),
    }
  }

  Err(ComputeError::NoDevice(
    "no backend compiled into this build reports a device".to_owned(),
  ))
}

/// Every device this binary can open right now.
///
/// Sets the runtime up first, as [`Compute::resolve`] does; if `settings` cannot be installed (a relative tuning
/// path, a `burn.toml` that [`init`](crate::init) refuses), it logs why and lists nothing rather than open a device
/// under a configuration read from files.
#[must_use]
pub fn devices(settings: &Settings) -> Vec<DeviceIdentity> {
  match runtime::init(settings) {
    Ok(()) | Err(ComputeError::AlreadyInitialised) => {}
    Err(error) => {
      tracing::warn!(%error, "devices: the runtime cannot be set up, so no device is opened");
      return Vec::new();
    }
  }

  let mut found = Vec::new();

  // Sequential: a machine has a handful of devices, and this crate does not depend on rayon.
  for &backend in BUILT {
    for (index, device) in open::list(backend).into_iter().enumerate() {
      let index = u32::try_from(index).unwrap_or(u32::MAX);
      found.push(identity::identify(&device, backend, index));
    }
  }

  found
}
