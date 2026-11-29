//! The device every benchmark of the `compute`, `nn`, `weights` and `text` suites runs on, and what names it in a
//! report.
//!
//! One device per process: the compute runtime takes one set of settings per process, so two suites of one run share
//! the tuning folder and the resolved device. A quick run is always on Flex; a full run reads `THE_DEVICE`.
//!
//! The tuning folder is the one every host uses: the compute area of the run's store (`<store>/local/compute`, under
//! which the runtime keeps one folder per build fingerprint). A run with no store keeps it beside its scratch folders,
//! under the workspace's `res/`. The first suite of a process fixes it. A build with a GPU backend makes the build
//! fingerprint's folder there even when the run is on Flex; Flex writes no tuning state into it.

use std::path::PathBuf;
use std::sync::OnceLock;

use the::compute::{Backend, Compute, DeviceIdentity, DeviceSpec, Settings, measure};

use crate::error::BenchError;
use crate::machine::Accelerator;
use crate::suite::Suite;

/// What a device resolved to: the device, or what it said when it would not resolve.
type Resolved = Result<Compute, String>;

/// The settings of this process, made from the tuning folder `tuning` gives the first time any suite asks.
///
/// # Errors
///
/// What `tuning` returns: no store and no place for scratch files, or a store area that cannot be made.
fn settings(tuning: impl FnOnce() -> Result<PathBuf, BenchError>) -> Result<&'static Settings, BenchError> {
  /// The settings the first suite of the process installed.
  static SETTINGS: OnceLock<Settings> = OnceLock::new();

  if let Some(settings) = SETTINGS.get() {
    return Ok(settings);
  }

  let tuning = tuning()?;

  Ok(SETTINGS.get_or_init(|| Settings::in_dir(tuning)))
}

/// Flex when `quick`, else the device `THE_DEVICE` names (`auto` without it), under the process's settings.
///
/// # Errors
///
/// As [`settings`], and [`BenchError::Other`] holding the resolution's own message, for a name that does not parse,
/// a backend this build lacks, or a device the machine does not have.
fn on(quick: bool, tuning: impl FnOnce() -> Result<PathBuf, BenchError>) -> Result<&'static Compute, BenchError> {
  /// The Flex device, resolved the first time a quick run asks.
  static QUICK: OnceLock<Resolved> = OnceLock::new();
  /// The device `THE_DEVICE` names, resolved the first time a full run asks.
  static FULL: OnceLock<Resolved> = OnceLock::new();

  let settings = settings(tuning)?;
  let resolve = |spec: Option<DeviceSpec>| {
    Compute::resolve(spec, settings).map_err(|error| the_store::WithCauses(&error).to_string())
  };

  let resolved = if quick {
    QUICK.get_or_init(|| resolve(Some(DeviceSpec::FLEX)))
  } else {
    FULL.get_or_init(|| resolve(None))
  };

  resolved.as_ref().map_err(|message| BenchError::other(message.clone()))
}

/// The device of `suite`: Flex in a quick run, else the one `THE_DEVICE` names. The report names it as the run's
/// accelerator when it is not the CPU backend.
///
/// # Errors
///
/// As [`on`].
pub(crate) fn shared(suite: &mut Suite) -> Result<&'static Compute, BenchError> {
  let compute = on(suite.quick(), || suite.tuning())?;
  suite.ran_on(accelerator(compute.identity()));

  Ok(compute)
}

/// Flex, whatever the run names: for a suite whose work is defined on the CPU backend.
///
/// # Errors
///
/// As [`on`].
pub(crate) fn flex(suite: &mut Suite) -> Result<&'static Compute, BenchError> {
  let compute = on(true, || suite.tuning())?;
  suite.ran_on(None);

  Ok(compute)
}

/// Flex, for a unit test that makes a step without a suite. Its tuning folder is the one a run with no store uses,
/// beside the scratch folders under the workspace's `res/tmp`.
///
/// # Errors
///
/// As [`on`], and [`BenchError::NoScratch`] outside a workspace.
#[cfg(test)]
pub(crate) fn for_tests() -> Result<&'static Compute, BenchError> {
  on(true, || {
    crate::scratch::Scratch::under(Some(the::store::scratch_root()?)).tuning()
  })
}

/// The accelerator a report names for a run on `identity`: `None` for the CPU backend.
pub(crate) fn accelerator(identity: &DeviceIdentity) -> Option<Accelerator> {
  (identity.id.backend != Backend::Flex).then(|| Accelerator {
    backend: identity.id.backend,
    name: identity.name.clone(),
    memory_bytes: identity.memory_bytes.unwrap_or(0),
    driver: identity.driver.clone(),
  })
}

/// One line saying which device a suite ran on, for the note under its table.
pub(crate) fn describe(compute: &Compute) -> String {
  let identity = compute.identity();
  let floats: Vec<String> = identity
    .floats
    .iter()
    .map(|kind| format!("{kind:?}").to_lowercase())
    .collect();

  format!(
    "device: {} ({}), {} memory, computes in {}",
    identity.id,
    identity.name,
    if identity.unified_memory { "unified" } else { "separate" },
    floats.join(", ")
  )
}

/// Waits for the device to finish what was queued: a routine calls it inside the timed closure, or it times only the
/// enqueue.
///
/// # Errors
///
/// [`BenchError::Other`] when a queued operation failed.
pub(crate) fn sync(compute: &Compute) -> Result<(), BenchError> {
  measure::sync(compute).map_err(BenchError::other)
}
