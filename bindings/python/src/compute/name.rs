//! A device as Python names it: `'auto'`, a backend, a `(backend, index)` pair or a resolved `Device`, read once at
//! the boundary into the library's [`DeviceSpec`].

use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyString, PyTuple};
use the::compute::{Backend, DeviceId, DeviceSpec};

use super::to_py_compute;
use crate::choice::Choice;

/// A device argument, typed `thought_embeddings.compute.DeviceName` in the stubs.
///
/// A name is parsed by [`DeviceSpec`]'s own parser, so a bad one raises `ComputeError` listing every choice; a pair
/// is `(backend, index)`; any other object is read by its `id` (what a resolved `Device` carries).
///
/// # Examples
///
/// Shown in use by `compute.resolve`, whose doctest passes `'flex'`, `('flex', 0)` and a resolved `Device`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceName(pub(crate) DeviceSpec);

impl DeviceName {
  /// `auto`: the first backend this build holds that reports a device.
  pub(crate) const AUTO: Self = Self(DeviceSpec::Auto);

  /// `flex:0`: the portable CPU backend's one device, always compiled in.
  pub(crate) const FLEX: Self = Self(DeviceSpec::FLEX);
}

/// `name` parsed as a device, the error being `ComputeError` with the choices.
fn parse(name: &str) -> PyResult<DeviceSpec> {
  name.parse().map_err(to_py_compute)
}

impl<'a, 'py> FromPyObject<'a, 'py> for DeviceName {
  type Error = PyErr;

  const INPUT_TYPE: PyStaticExpr = PyStaticExpr::Attribute {
    value: &PyStaticExpr::Name {
      id: "thought_embeddings.compute",
    },
    attr: "DeviceName",
  };

  fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
    if obj.is_instance_of::<PyString>() {
      let name: PyBackedStr = obj.extract()?;

      return parse(&name).map(Self);
    }

    if let Ok(pair) = obj.cast::<PyTuple>() {
      let (Choice(backend), index): (Choice<Backend>, u32) = pair.extract()?;

      return Ok(Self(DeviceSpec::Named(DeviceId::new(backend, index))));
    }

    let id: PyBackedStr = obj.getattr("id")?.extract()?;

    parse(&id).map(Self)
  }
}
