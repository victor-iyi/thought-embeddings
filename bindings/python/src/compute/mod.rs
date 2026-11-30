//! `thought_embeddings.compute`: which devices this build can open, one of them resolved by name, and a device warmed
//! for an experiment.
//!
//! Devices cross as records (plain dicts) that the Python package turns into frozen dataclasses. Every device of a
//! process is opened under one set of runtime settings (see [`settings`]).

mod name;
mod settings;
mod warming;

use pyo3::prelude::*;
use the::compute::{Compute, ComputeError as Error};

pub(crate) use name::DeviceName;
pub(crate) use settings::process as process_settings;
pub(crate) use warming::{start_warm, warm};

use crate::convert::plain;
use crate::error::native_error;
use crate::store::to_py;
use crate::view::{Typed, record_hint};

record_hint!(DeviceHint, DevicesHint, "thought_embeddings.compute", "DeviceRecord");

native_error! {
  /// An error raised by the compute layer.
  ///
  /// Raised for a device name that does not parse, a backend this build lacks, a device the machine does not have,
  /// a precision this phase does not run, or an experiment `warm` cannot plan or run.
  ///
  /// Store failures raise `StoreError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     compute.resolve('tpu')
  ///     ... except thought_embeddings.compute.ComputeError as error:
  ///     ...     print('choose one of' in str(error))
  ///     True
  ComputeError in "thought_embeddings.compute";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(ComputeError('no device'))
  ///     'no device'
  new;

  /// The compute layer's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps a compute error to its Python exception: store failures keep their own class.
pub(crate) fn to_py_compute(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    other => PyErr::new::<ComputeError, _>(crate::error::with_causes(&other)),
  }
}

/// Lists every device the backends compiled into this build can open now.
///
/// A backend that reports no device lists nothing. Opening a device is cheap on the CPU and may take a moment on a
/// GPU the first time.
///
/// Returns:
///     One record per device: `id`, `backend`, `index`, `name`, `memory_bytes` (or None), `unified_memory`,
///     `driver` (or None), `floats` and `fingerprint`.
///
/// Raises:
///     StoreError: The tuning folder cannot be created.
///
/// Example:
///     >>> [device['id'] for device in _native.compute.devices()][-1]
///     'flex:0'
#[pyfunction]
pub(crate) fn devices(py: Python<'_>) -> PyResult<Typed<'_, DevicesHint>> {
  let settings = process_settings(None).map_err(to_py_compute)?;
  let found = py.detach(move || the::compute::devices(&settings));

  Ok(Typed::new(plain(py, &found)?))
}

/// Resolves a device by name and says what it is.
///
/// Args:
///     device: `auto` (the first backend this build holds that reports a device), a backend (`flex`, `metal`, `cuda`,
///         `rocm`, `vulkan`), a `(backend, index)` pair such as `('cuda', 1)`, or a resolved `Device`.
///
/// Returns:
///     The device's record, as `devices` lists it.
///
/// Raises:
///     ComputeError: The name does not parse (the message lists the choices), the backend is not compiled into this
///         build, or the machine has no such device.
///
/// Example:
///     >>> _native.compute.resolve('flex')['id']
///     'flex:0'
///     >>> _native.compute.resolve(('flex', 0))['id']
///     'flex:0'
#[pyfunction]
#[pyo3(signature = (device = DeviceName::AUTO))]
pub(crate) fn resolve(py: Python<'_>, device: DeviceName) -> PyResult<Typed<'_, DeviceHint>> {
  let settings = process_settings(None).map_err(to_py_compute)?;
  let device = device.0;

  let identity = py
    .detach(move || Compute::resolve(Some(device), &settings).map(|compute| compute.identity().clone()))
    .map_err(to_py_compute)?;

  Ok(Typed::new(plain(py, &identity)?))
}
