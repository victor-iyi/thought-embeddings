//! The pieces every record class shares: [`dict`], [`json`], [`shown`] and the `record!` macro that declares a class.

use std::fmt::Display;

use pyo3::prelude::*;
use serde::Serialize;

use crate::convert::plain;
use crate::store::to_py;
use crate::view::{Hint, Typed};

/// A serialisable value as plain Python objects, typed in the stubs as the `TypedDict` `H` names.
///
/// # Errors
///
/// As [`plain`]: the value's own serialiser failing, or a number that does not fit a Python object.
///
/// # Examples
///
/// Shown in use by every record class's `to_dict` (`Metric.to_dict`, `Scorecard.to_dict`), whose keys
/// `tests/verdict/test_verdict.py` checks against the `TypedDict` the stubs name.
pub(super) fn dict<'py, H: Hint>(py: Python<'py>, value: &impl Serialize) -> PyResult<Typed<'py, H>> {
  plain(py, value).map(Typed::new)
}

/// A serialisable value as JSON text, compact or indented by `indent` spaces.
///
/// A number that is not finite is `null`, as JSON has no other spelling for it.
///
/// # Errors
///
/// A `StoreError` carrying the serialiser's message if it cannot be serialised.
pub(super) fn json(value: &impl Serialize, indent: Option<usize>) -> PyResult<String> {
  let Some(indent) = indent else {
    return serde_json::to_string(value).map_err(to_py);
  };

  let spaces = " ".repeat(indent);
  let format = serde_json::ser::PrettyFormatter::with_indent(spaces.as_bytes());
  let mut out = Vec::new();
  let mut serializer = serde_json::Serializer::with_formatter(&mut out, format);

  value.serialize(&mut serializer).map_err(to_py)?;

  String::from_utf8(out).map_err(to_py)
}

/// Declares a frozen Python class around a Rust record: its text, `to_dict` (typed by the hint after `as`) and
/// `to_json` are shared, and the getters follow the `;`.
macro_rules! record {
  (
    $(#[$meta:meta])*
    $class:ident($name:literal) wraps $inner:ty as $hint:ty, text = $text:expr;
    $($extra:tt)*
  ) => {
    $(#[$meta])*
    #[pyclass(name = $name, module = "thought_embeddings.verdict", frozen, eq)]
    #[derive(Clone, PartialEq)]
    pub(crate) struct $class {
      /// The Rust record.
      pub(crate) inner: $inner,
    }

    impl $class {
      /// Wraps a record.
      pub(crate) const fn new(inner: $inner) -> Self {
        Self { inner }
      }
    }

    #[pymethods]
    impl $class {
      $($extra)*

      /// The record as text: every field it carries, never a bare number.
      fn __repr__(&self) -> String {
        let text: fn(&$inner) -> String = $text;
        text(&self.inner)
      }

      /// The same text as `repr`.
      fn __str__(&self) -> String {
        self.__repr__()
      }

      /// The record as plain Python objects: dicts, lists, strings and numbers.
      ///
      /// Returns:
      ///     The record's fields; a number that is not finite is None.
      fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<$crate::view::Typed<'py, $hint>> {
        $crate::verdict::record::dict(py, &self.inner)
      }

      /// The record as JSON.
      ///
      /// Args:
      ///     indent: Spaces per level, or None for one compact line.
      ///
      /// Returns:
      ///     The JSON text; a number that is not finite is null.
      #[pyo3(signature = (*, indent = None))]
      fn to_json(&self, indent: Option<usize>) -> PyResult<String> {
        $crate::verdict::record::json(&self.inner, indent)
      }
    }
  };
}

/// The text of a record that has a `Display`.
pub(super) fn shown<T: Display>(value: &T) -> String {
  value.to_string()
}

pub(super) use record;
