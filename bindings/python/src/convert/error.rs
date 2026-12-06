//! The error a conversion stops with.
//!
//! # Examples
//!
//! Shown in use by `tests/package/test_convert.py::test_every_record_is_plain_python`.

use std::convert::Infallible;
use std::fmt::{self, Display};

use pyo3::prelude::*;

use crate::store::to_py;

/// Why a conversion stopped: serde's own complaint, or Python refusing to build an object.
#[derive(Debug)]
pub(super) enum ConvertError {
  /// The value cannot be serialised; the text is serde's message.
  Serde(String),
  /// Python raised while an object was built (in practice only `MemoryError`).
  Python(PyErr),
}

impl Display for ConvertError {
  fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Serde(message) => out.write_str(message),
      Self::Python(error) => Display::fmt(error, out),
    }
  }
}

impl std::error::Error for ConvertError {}

impl serde::ser::Error for ConvertError {
  fn custom<T: Display>(message: T) -> Self {
    Self::Serde(message.to_string())
  }
}

impl From<PyErr> for ConvertError {
  fn from(error: PyErr) -> Self {
    Self::Python(error)
  }
}

impl From<Infallible> for ConvertError {
  fn from(never: Infallible) -> Self {
    match never {}
  }
}

impl From<ConvertError> for PyErr {
  fn from(error: ConvertError) -> Self {
    match error {
      ConvertError::Serde(message) => to_py(message),
      ConvertError::Python(error) => error,
    }
  }
}
