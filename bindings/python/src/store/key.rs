//! An artifact's key at the Python boundary: [`PyKey`] and the `Key` alias its signatures show.
//!
//! # Examples
//!
//! Shown in use by `tests/store/test_native_store.py::test_params_are_part_of_the_key`.

use std::convert::Infallible;

use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::PyString;
use the::store::Key;

use super::to_py;

/// The type hint of a key: the alias `Key` the store module declares.
const KEY_HINT: PyStaticExpr = PyStaticExpr::Attribute {
  value: &PyStaticExpr::Name {
    id: crate::choice::module_path!(store),
  },
  attr: "Key",
};

/// The alias `Key` the store module declares: `str` at run time and in the stubs, named so a signature says what it
/// takes.
pub(crate) struct KeyAlias;

impl<'py> IntoPyObject<'py> for KeyAlias {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = PyErr;

  const OUTPUT_TYPE: PyStaticExpr = PyStaticExpr::Subscript {
    value: &crate::choice::TYPE_ALIAS,
    slice: &PyStaticExpr::Name { id: "str" },
  };

  fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
    let alias = py.import("typing")?.getattr("TypeAliasType")?;

    alias.call1(("Key", py.get_type::<PyString>()))
  }
}

/// An artifact's key at the Python boundary: read from 64 lowercase hex characters, written as them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PyKey(pub Key);

impl<'a, 'py> FromPyObject<'a, 'py> for PyKey {
  type Error = PyErr;

  const INPUT_TYPE: PyStaticExpr = KEY_HINT;

  fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
    let text: PyBackedStr = obj.extract()?;

    text.parse().map(Self).map_err(|_| {
      to_py(format!(
        "{} is not a valid key: a key is 64 lowercase hex characters, as the store returns them",
        crate::convert::quoted(&text)
      ))
    })
  }
}

impl<'py> IntoPyObject<'py> for PyKey {
  type Target = PyString;
  type Output = Bound<'py, PyString>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = KEY_HINT;

  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(PyString::new(py, &self.0.to_hex()))
  }
}
