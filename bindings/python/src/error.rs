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
