//! `IngestError`, the engine's Python exception, and the mapping from the engine's errors to Python's.

use pyo3::prelude::*;
use the::ingest::IngestError as Error;

use crate::error::native_error;
use crate::store::to_py;

native_error! {
  /// An error raised while ingesting a dataset.
  ///
  /// Raised for an unknown dataset id, a missing source folder, an unreadable or malformed source file, a failed
  /// download, or a native artifact that does not hold together. Store failures raise `StoreError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     thought_embeddings.ingest.build(store, 'zuco9')
  ///     ... except thought_embeddings.ingest.IngestError as error:
  ///     ...     print(type(error).__name__)
  ///     IngestError
  IngestError in "thought_embeddings.ingest";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(IngestError('no source folder'))
  ///     'no source folder'
  new;

  /// The engine's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps an engine error to its Python exception.
///
/// Store failures stay `StoreError` and IR failures `IrError`. Everything else is an `IngestError` with the engine's
/// message.
pub(crate) fn to_py_ingest(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    Error::Ir(error) => crate::ir::to_py_ir(error),
    other => PyErr::new::<IngestError, _>(crate::error::with_causes(&other)),
  }
}
