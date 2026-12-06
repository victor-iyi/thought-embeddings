//! Conversions of an existing JSON value and of any object to Python.
//!
//! # Examples
//!
//! Shown in use by `tests/package/test_convert.py::test_a_verdict_record_dict_equals_its_json`.

use pyo3::BoundObject as _;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde_json::Value;

/// Converts a JSON value to `None`, `bool`, `int`, `float`, `str`, `list` or `dict`, recursively.
///
/// Integers stay exact: an unsigned value above `i64::MAX` (a 64-bit content id, say) becomes the same Python `int`,
/// never a float. Object keys arrive sorted, as `serde_json` stores them.
///
/// # Errors
///
/// Any `PyErr` Python raises while building a `list` or `dict` (in practice only `MemoryError`).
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
        // serde_json holds only finite floats, so a number that is neither integer is always an `f64`.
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

/// `repr(value)` as Python computes it, for `__repr__` methods that must quote the way Python does.
///
/// Rust's `{:?}` quotes strings with `"` and prints `true`; Python's `repr` quotes with `'` (switching to `"` when the
/// text holds a `'`) and prints `True`, so a `__repr__` built from it reads as Python. `value` is anything PyO3 can
/// convert, such as `&str`, `bool` or `&Path`.
///
/// # Errors
///
/// The conversion's error, or whatever the object's own `__repr__` raises.
pub(crate) fn repr<'py, T>(py: Python<'py>, value: T) -> PyResult<String>
where
  T: IntoPyObject<'py>,
{
  let object = value.into_pyobject(py).map_err(Into::into)?.into_bound().into_any();

  Ok(object.repr()?.to_string())
}

/// `text` quoted as Python's `repr` quotes a `str`, for error messages built where no interpreter is at hand.
///
/// Single quotes, or double ones when the text holds a `'` and no `"`; a backslash and the chosen quote are escaped.
/// A message then names a value the way the caller typed it (`no subject 'ZAB'`), not in Rust's `"ZAB"`.
///
/// # Examples
///
/// Shown in use by `tests::a_quoted_text_reads_as_pythons_repr_of_it`, and by the `KeyError` of
/// `Readings.subject('nobody')`, which reads `no subject 'nobody'; the readings hold ...`.
pub(crate) fn quoted(text: &str) -> String {
  let quote = if text.contains('\'') && !text.contains('"') {
    '"'
  } else {
    '\''
  };
  let mut out = String::with_capacity(text.len() + 2);

  out.push(quote);

  for character in text.chars() {
    if character == '\\' || character == quote {
      out.push('\\');
    }

    out.push(character);
  }

  out.push(quote);

  out
}

#[cfg(test)]
mod tests {
  use super::quoted;

  #[test]
  fn a_quoted_text_reads_as_pythons_repr_of_it() {
    assert_eq!(quoted("ZAB"), "'ZAB'");
    assert_eq!(quoted("it's"), "\"it's\"");
    assert_eq!(quoted("a'b\"c"), "'a\\'b\"c'");
    assert_eq!(quoted("back\\slash"), "'back\\\\slash'");
  }
}
