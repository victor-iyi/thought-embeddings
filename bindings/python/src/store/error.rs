//! `StoreError`, the store's Python exception, and the mapping from any Rust failure to it.

use pyo3::prelude::*;

use crate::error::native_error;

native_error! {
  /// An error raised by the store.
  ///
  /// Raised for a refused path, a bad key, a missing artifact, a failed verification or an I/O failure. Its text is
  /// the store's message.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     store.verify('not-a-key')
  ///     ... except StoreError as error:
  ///     ...     print(error)
  ///     'not-a-key' is not a valid key: a key is 64 lowercase hex characters, as the store returns them
  StoreError in "thought_embeddings.store";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(StoreError('no such pin'))
  ///     'no such pin'
  new;

  /// The store's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Wraps an error or a message as a Python `StoreError` whose text is the error's message and every cause beneath it.
///
/// `error` is usually a [`the::store::StoreError`], a serde error or a plain message (`String` or `&str`).
pub(crate) fn to_py(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> PyErr {
  let error = error.into();

  PyErr::new::<StoreError, _>(crate::error::with_causes(&*error))
}
