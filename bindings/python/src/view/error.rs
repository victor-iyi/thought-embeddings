//! `ViewError`, the view layer's Python exception, and the mapping from a Rust view error to it.
//!
//! # Examples
//!
//! Shown in use by `tests/view/test_view.py::test_requests_that_cannot_be_met_raise_with_the_choices`.

use pyo3::prelude::*;
use the::view::ViewError as Error;

use crate::error::native_error;
use crate::ir::to_py_ir;
use crate::store::to_py;

native_error! {
  /// An error raised by a view: a request it cannot meet, or a fit applied in another frame.
  ///
  /// Also raised for a capability or stream the dataset lacks.
  ///
  /// Store and IR failures raise `StoreError` and `IrError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     view.stream('audio')
  ///     ... except thought_embeddings.view.ViewError as error:
  ///     ...     print(type(error).__name__)
  ///     ViewError
  ViewError in "thought_embeddings.view";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(ViewError('no such task'))
  ///     'no such task'
  new;

  /// The view's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps a view error to its Python exception: store and IR failures and cancellations keep their own classes.
pub(crate) fn to_py_view(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    // The store's own class, as before the view had a variant of its own for it.
    Error::Cancelled => to_py(the::store::StoreError::Cancelled),
    Error::Ir(error) => to_py_ir(error),
    other => PyErr::new::<ViewError, _>(crate::error::with_causes(&other)),
  }
}
