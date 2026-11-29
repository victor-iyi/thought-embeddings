//! The shape every exception class of the package shares: a message, a constructor and `__str__`.
//!
//! [`native_error!`] declares one class per area (`StoreError`, `IngestError`, `IrError`), each beside the code that
//! raises it. Only the names and the docstrings differ, so they are the macro's arguments.

// A class rather than `create_exception!`, so it is recorded in the library and appears in the generated stub.
/// Declares a Python exception class named `$name` in the Python module `$module`, holding one message.
///
/// The three doc comments are the Python docstrings of the class, of its constructor and of `__str__`, in that
/// order; they are passed through as written, so the generated stubs show them unchanged.
macro_rules! native_error {
  (
    $(#[$($class:tt)*])*
    $name:ident in $module:tt;
    $(#[$($new:tt)*])*
    new;
    $(#[$($text:tt)*])*
    str;
  ) => {
    $(#[$($class)*])*
    #[pyo3::pyclass(extends = pyo3::exceptions::PyException, module = $module, frozen)]
    pub(crate) struct $name {
      /// The message `str(error)` returns.
      message: String,
    }

    #[pyo3::pymethods]
    impl $name {
      $(#[$($new)*])*
      #[new]
      fn new(message: String) -> Self {
        Self { message }
      }

      $(#[$($text)*])*
      fn __str__(&self) -> &str {
        &self.message
      }
    }
  };
}

pub(crate) use native_error;

/// The message of an `IndexError` for `position` among `count` items of `what`: what was asked, and what is there.
///
/// A negative position counts from the end, as Python's own sequences do, so the message says both ends.
///
/// # Examples
///
/// Shown in use by `tests::an_index_out_of_range_says_what_is_there`, and by `plan[99]` on a plan of 3 runs:
/// `run 99 is out of range: the plan has 3 runs (0 to 2, or -3 to -1 from the end)`.
pub(crate) fn out_of_range(what: &str, position: impl std::fmt::Display, count: usize) -> String {
  match count {
    0 => format!("{what} {position} is out of range: there are no {what}s"),
    1 => format!("{what} {position} is out of range: there is one {what} (0, or -1 from the end)"),
    _ => format!(
      "{what} {position} is out of range: there are {count} {what}s (0 to {}, or -{count} to -1 from the end)",
      count - 1
    ),
  }
}

#[cfg(test)]
mod tests {
  use super::out_of_range;

  #[test]
  fn an_index_out_of_range_says_what_is_there() {
    assert_eq!(
      out_of_range("run", 99, 3),
      "run 99 is out of range: there are 3 runs (0 to 2, or -3 to -1 from the end)"
    );
    assert_eq!(
      out_of_range("fold", -2, 1),
      "fold -2 is out of range: there is one fold (0, or -1 from the end)"
    );
    assert_eq!(out_of_range("fold", 0, 0), "fold 0 is out of range: there are no folds");
  }
}
