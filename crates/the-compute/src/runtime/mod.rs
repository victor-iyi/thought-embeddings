//! Backend set-up that runs once per process, before the first device: `Settings` and `init`.
//!
//! Burn and CubeCL would otherwise read `burn.toml` and `cubecl.toml` from the working directory upward, read
//! `CUBECL_*` variables, and keep their tuning state under `target/` or the user's cache folder. `init` installs a
//! configuration built from CubeCL's defaults instead, with every cache under one absolute folder inside the store.
//! Burn's own settings (fusion, the autodiff log) are set from their defaults in every build, so a `burn.toml` is
//! ignored on Flex as on a GPU backend.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, PoisonError};

mod tuning;

use serde::{Deserialize, Serialize};
use the_store::Cancel;

pub use tuning::TuningReport;
pub(crate) use tuning::digest;

use crate::error::ComputeError;

/// How hard CubeCL searches for the fastest kernel of a new shape. Not keyed: it changes speed, not the recipe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Autotune {
  /// The fewest candidates: the default, since a cold first step costs far less than at `balanced`.
  #[default]
  Minimal,
  /// CubeCL's own default.
  Balanced,
}

/// How the backends of this process are set up; one value per process.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Settings {
  /// The autotune level.
  pub autotune: Autotune,
  /// Whether compiled kernels are kept in the tuning folder for the next process.
  pub compile_cache: bool,
  /// The folder all tuning state lives under; absolute. Hosts pass the store's compute area,
  /// [`Store::local`](the_store::Store::local) of [`areas::COMPUTE`](the_store::areas::COMPUTE).
  pub tuning: PathBuf,
}

impl Settings {
  /// The default settings (`minimal` autotune, compiled kernels kept) with tuning state under `tuning`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_compute::{Autotune, Settings};
  ///
  /// let settings = Settings::in_dir("/data/store/local/compute");
  /// assert_eq!(settings.autotune, Autotune::Minimal);
  /// assert!(settings.compile_cache);
  /// ```
  #[must_use]
  pub fn in_dir(tuning: impl Into<PathBuf>) -> Self {
    Self {
      autotune: Autotune::Minimal,
      compile_cache: true,
      tuning: tuning.into(),
    }
  }
}

// A mutex rather than a once-cell, so a call that failed before it installed anything (a relative path, a tuning
// folder that could not be created) can be made again. Once Burn's or CubeCL's configuration has been set or read,
// it is fixed for the process: a call that finds it read from files fails with `ConfigAlreadyRead`, and every later
// call with other settings after an install fails with `AlreadyInitialised`.
/// The settings `init` installed, if it ran.
static INSTALLED: Mutex<Option<Settings>> = Mutex::new(None);

/// Starts from `CubeClRuntimeConfig::default()` (no file, no environment), applies `settings`, installs it.
///
/// Call it once per process before the first device; [`Compute::resolve`](crate::Compute::resolve) calls it too, so
/// a second call with the same settings does nothing. A build without a GPU backend has no CubeCL to configure: there
/// it checks its arguments, records them, and sets Burn's own settings from their defaults, as a GPU build does.
///
/// # Errors
///
/// [`ComputeError::RelativePath`] for a relative tuning path, [`ComputeError::AlreadyInitialised`] for a second call
/// with other settings, [`ComputeError::ConfigAlreadyRead`] when Burn's or CubeCL's configuration was read from
/// files or variables before the first call (a tensor made or, on a GPU build, a device opened first), and
/// [`ComputeError::Io`] when the tuning folder cannot be created.
///
/// # Examples
///
/// ```
/// use the_compute::{ComputeError, Settings, init};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let tuning = tempfile::tempdir()?;
/// let settings = Settings::in_dir(tuning.path());
///
/// init(&settings)?;
/// init(&settings)?;
/// assert!(matches!(init(&Settings::in_dir("relative")), Err(ComputeError::RelativePath(_))));
/// # Ok(())
/// # }
/// ```
pub fn init(settings: &Settings) -> Result<(), ComputeError> {
  if !settings.tuning.is_absolute() {
    return Err(ComputeError::RelativePath(settings.tuning.clone()));
  }

  let mut installed = INSTALLED.lock().unwrap_or_else(PoisonError::into_inner);

  if let Some(current) = installed.as_ref() {
    return if current == settings {
      Ok(())
    } else {
      Err(ComputeError::AlreadyInitialised)
    };
  }

  install(settings)?;
  *installed = Some(settings.clone());
  tracing::info!(tuning = %tuning_dir(settings).display(), autotune = ?settings.autotune, "compute runtime set up");

  Ok(())
}

/// What the tuning folder of `settings` ([`tuning_dir`]) holds: its files, bytes, newest modification time and
/// digest. A host that lists devices without opening them reads it here; [`Compute::tuning_report`] reads the same
/// folder for an open device.
///
/// [`Compute::tuning_report`]: crate::Compute::tuning_report
///
/// # Errors
///
/// [`ComputeError::Io`] when a tuning file cannot be listed, measured or read, and [`ComputeError::Store`] holding
/// [`the_store::StoreError::Cancelled`] when `cancel` fires.
///
/// # Examples
///
/// ```
/// use the_compute::Settings;
/// use the_compute::runtime::tuning_report;
/// use the_store::Cancel;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let tuning = tempfile::tempdir()?;
/// let report = tuning_report(&Settings::in_dir(tuning.path()), &Cancel::new())?;
///
/// assert!(!report.has_state(), "nothing was tuned yet");
/// assert!(report.folder.is_absolute());
/// # Ok(())
/// # }
/// ```
pub fn tuning_report(settings: &Settings, cancel: &Cancel) -> Result<TuningReport, ComputeError> {
  tuning::report(&tuning_dir(settings), cancel)
}

/// The folder CubeCL keeps its state in for this build on this host: `<tuning>/<build fingerprint>`.
///
/// The fingerprint covers what is known before a device opens: the operating system and its version, the CPU
/// architecture, the exact Burn and CubeCL versions and the backends compiled in. An upgrade of any of them starts
/// a clean folder; CubeCL keeps each device's kernels apart inside it. A GPU driver is not among them: it is known
/// only once a device opens, after the configuration that names this folder is fixed. On CUDA or ROCm, a driver
/// upgrade without an operating system upgrade keeps the folder.
#[must_use]
pub fn tuning_dir(settings: &Settings) -> PathBuf {
  settings.tuning.join(build_fingerprint())
}

/// The build fingerprint [`tuning_dir`] names its folder by: 16 hex digits, computed once.
fn build_fingerprint() -> &'static str {
  static FINGERPRINT: OnceLock<String> = OnceLock::new();

  FINGERPRINT.get_or_init(|| {
    let backends: Vec<&str> = crate::BUILT.iter().map(|backend| backend.name()).collect();
    let parts = [
      std::env::consts::OS,
      std::env::consts::ARCH,
      crate::device::os_version(),
      crate::numerics::BURN_VERSION,
      crate::numerics::CUBECL_VERSION,
      &backends.join(","),
    ];

    let mut hex = crate::device::digest_parts("thought-embeddings 2026-11 tuning folder", &parts).to_hex();
    hex.truncate(16);

    hex.to_string()
  })
}

/// Installs CubeCL's and Burn's configurations, both built from their defaults, with the caches under the tuning
/// folder.
#[cfg(any(feature = "metal", feature = "cuda", feature = "rocm", feature = "vulkan"))]
fn install(settings: &Settings) -> Result<(), ComputeError> {
  use burn::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, autotune::AutotuneLevel, cache::CacheConfig};

  let dir = tuning_dir(settings);
  std::fs::create_dir_all(&dir).map_err(crate::error::io(&dir))?;

  burn_defaults()?;

  let mut config = CubeClRuntimeConfig::default();
  config.environment.path = CacheConfig::Directory(dir);
  config.autotune.disable_cache = false;
  config.autotune.level = match settings.autotune {
    Autotune::Minimal => AutotuneLevel::Minimal,
    Autotune::Balanced => AutotuneLevel::Balanced,
  };
  config.compilation.cache = settings.compile_cache;

  // `false` means something read the configuration first: a device opened before `init`, from files and variables.
  if !CubeClRuntimeConfig::try_set(config) {
    return Err(ComputeError::ConfigAlreadyRead);
  }

  Ok(())
}

/// Flex has no runtime configuration, tuning state or kernel cache: nothing to install, nothing written. What is
/// left is Burn's own settings, fixed from their defaults so a `burn.toml` cannot turn on the autodiff log.
#[cfg(not(any(feature = "metal", feature = "cuda", feature = "rocm", feature = "vulkan")))]
fn install(_settings: &Settings) -> Result<(), ComputeError> {
  burn_defaults()
}

/// Fixes Burn's own settings (fusion, the autodiff log) from their defaults, so a `burn.toml` is never read.
///
/// # Errors
///
/// [`ComputeError::ConfigAlreadyRead`] if something read Burn's settings first, from files: a tensor made before
/// `init`.
fn burn_defaults() -> Result<(), ComputeError> {
  use cubecl_environment::config::RuntimeConfig as _;

  if !burn::BurnConfig::try_set(burn::BurnConfig::default()) {
    return Err(ComputeError::ConfigAlreadyRead);
  }

  Ok(())
}
