//! The errors of the compute crate: a device that cannot be had, a precision that is refused, a runtime set up twice.

use std::path::PathBuf;

use the_store::StoreError;

use crate::device::{Backend, DeviceId};
use crate::precision::Precision;

/// The errors of the compute crate.
///
/// # Examples
///
/// ```
/// use the_compute::ComputeError;
///
/// let error = ComputeError::RelativePath("tuning".into());
/// assert_eq!(error.to_string(), "the tuning folder must be an absolute path, not `tuning`");
///
/// let error = ComputeError::NoDevice("cuda:1: this machine has 1 cuda device(s)".into());
/// assert_eq!(error.to_string(), "no such device on this machine: cuda:1: this machine has 1 cuda device(s)");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ComputeError {
  /// The backend exists but this binary was built without it; the message is the command that builds it.
  #[error(
    "the `{}` backend is not compiled into this build: rebuild with `cargo build --release --features the-compute/{feature}`",
    .backend.name()
  )]
  NotCompiled {
    /// The backend asked for.
    backend: Backend,
    /// The cargo feature of `the-compute` that compiles it in.
    feature: &'static str,
  },

  /// The backend is compiled in, but the device asked for is not on this machine.
  #[error("no such device on this machine: {0}")]
  NoDevice(String),

  /// A device name that does not parse; the message lists the choices.
  #[error("{0}")]
  Spec(String),

  /// A reduced precision this phase refuses; the message says what is missing.
  #[error("`{precision}` is refused on {device}: {}", .precision.missing())]
  PrecisionGate {
    /// The precision asked for.
    precision: Precision,
    /// The device it was asked of.
    device: DeviceId,
  },

  /// The runtime was set up already with other settings.
  #[error(
    "the compute runtime is already set up with other settings; call `init` once per process, with one set of \
     settings"
  )]
  AlreadyInitialised,

  /// Burn's or CubeCL's configuration was read from files or variables before `init` ran, so it can no longer be set.
  #[error(
    "the backend configuration was already read from files or variables, because a tensor or a device was made \
     before `init`; call `init` before the first tensor or device"
  )]
  ConfigAlreadyRead,

  /// A tuning folder given as a relative path; it must be absolute, so it never depends on the working directory.
  #[error("the tuning folder must be an absolute path, not `{}`", .0.display())]
  RelativePath(PathBuf),

  /// A device failed to finish its queued work.
  #[error("the device could not finish its work")]
  Execution(#[from] burn::tensor::ExecutionError),

  /// A file of the tuning folder could not be read or created.
  #[error("cannot read or create {}", .path.display())]
  Io {
    /// The file or folder.
    path: PathBuf,
    /// What went wrong.
    source: std::io::Error,
  },

  /// The store refused an operation.
  #[error(transparent)]
  Store(#[from] StoreError),
}

/// A closure that wraps an I/O error with the path it concerns, for `map_err`.
pub(crate) fn io(path: &std::path::Path) -> impl FnOnce(std::io::Error) -> ComputeError + '_ {
  move |source| ComputeError::Io {
    path: path.to_path_buf(),
    source,
  }
}
