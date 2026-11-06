//! Serde values as plain Python objects, for records whose shape the Rust crates already define.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde_json::Value;

/// Converts a JSON value to `None`, `bool`, `int`, `float`, `str`, `list` or `dict`, recursively.
pub(crate) fn to_python<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
  Ok(match value {
    Value::Null => py.None().into_bound(py),
    Value::Bool(flag) => flag.into_pyobject(py)?.to_owned().into_any(),
    Value::Number(number) => {
      if let Some(n) = number.as_u64() {
        n.into_pyobject(py)?.into_any()
      } else if let Some(n) = number.as_i64() {
        n.into_pyobject(py)?.into_any()
      } else {
        number.as_f64().unwrap_or(f64::NAN).into_pyobject(py)?.into_any()
      }
    }
    Value::String(text) => text.into_pyobject(py)?.into_any(),
    Value::Array(items) => {
      let list = PyList::empty(py);
      for item in items {
        list.append(to_python(py, item)?)?;
      }
      list.into_any()
    }
    Value::Object(entries) => {
      let dict = PyDict::new(py);
      for (name, item) in entries {
        dict.set_item(name, to_python(py, item)?)?;
      }
      dict.into_any()
    }
  })
}
