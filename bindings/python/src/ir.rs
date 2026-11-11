//! `thought_embeddings.ir`: THE-IR datasets and recordings, opened and checked in Rust, mapped by NumPy in Python.
//!
//! Opening a recording here runs every invariant check of [`the::ir::Recording::open`] once; the
//! Python layer then maps the checked tables with NumPy and never re-validates them. Records cross as plain `dict`s
//! (see [`crate::convert::to_python`]) with each artifact's directory added as `root`.

use std::path::PathBuf;

use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use the::ir::{ContentId, Dataset, IrError as Error, Level, Recording};
use the::store::Store;

use crate::convert::to_python;
use crate::store::{PyStore, to_py};

/// An error raised while reading THE-IR: a recording or dataset that breaks an invariant (a span out of order, an
/// extent past its span, a text id that does not hash from its text), another IR version, or a pinned dataset whose
/// recordings are gone from the store. Store failures raise `StoreError` instead.
///
/// Example:
///     >>> try:
///     ...     thought_embeddings.ir.open_recording(tempfile.mkdtemp())
///     ... except thought_embeddings.ir.IrError as error:
///     ...     print(type(error).__name__)
///     IrError
// A class rather than `create_exception!`, so it is recorded in the library and appears in the generated stub.
#[pyclass(extends = PyException, module = "thought_embeddings.ir", frozen)]
pub(crate) struct IrError {
  /// The message `str(error)` returns.
  message: String,
}

#[pymethods]
impl IrError {
  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(IrError('span out of order'))
  ///     'span out of order'
  #[new]
  fn new(message: String) -> Self {
    Self { message }
  }

  /// The reader's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  fn __str__(&self) -> &str {
    &self.message
  }
}

/// Maps an IR error to its Python exception: a store failure stays a `StoreError`, anything else is an `IrError`.
///
/// # Arguments
///
/// * `error` - The failure [`Recording::open`], [`Dataset::open`] or the ingest engine reported.
pub(crate) fn to_py_ir(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    other => PyErr::new::<IrError, _>(other.to_string()),
  }
}

/// A description serialised to a JSON object, with `dir` added as its `root`.
///
/// # Arguments
///
/// * `description` - A recording's meta or a dataset's index, already serialised; it must be a JSON object.
/// * `dir` - The artifact directory it was read from.
///
/// # Errors
///
/// A `StoreError` carrying the serialiser's message if serialising failed.
fn with_root(description: serde_json::Result<serde_json::Value>, dir: &std::path::Path) -> PyResult<serde_json::Value> {
  let mut record = description.map_err(to_py)?;
  record["root"] = dir.to_string_lossy().into_owned().into();

  Ok(record)
}

/// Opens a recording artifact directory and checks every invariant (shapes, row references, span bounds, text ids).
///
/// Args:
///     path: The recording's directory.
///
/// Returns:
///     The recording's description (`recording.json`) with its directory as `root`.
///
/// Raises:
///     IrError: The directory is not a valid recording of this IR version.
///     StoreError: A table could not be mapped.
///
/// Example:
///     >>> meta = open_recording(dataset_index(store, 'zuco1')['recordings'][0]['root'])
///     >>> meta['id']['subject'], meta['form']
///     ('ZAA', 'segmented')
#[pyfunction]
#[pyo3(signature = (path) -> "dict[str, object]")]
pub(crate) fn open_recording(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
  let recording = py.detach(move || Recording::open(path)).map_err(to_py_ir)?;
  let record = with_root(serde_json::to_value(recording.meta()), recording.dir())?;

  Ok(to_python(py, &record)?.unbind())
}

/// Opens a dataset artifact directory: its index, with every recording's key, identity, streams and event counts.
///
/// Recording directories are not resolved here (a bare directory has no store); use `dataset_index` for that.
///
/// Args:
///     path: The dataset's directory.
///
/// Returns:
///     The dataset index (`dataset.json`) with its directory as `root`.
///
/// Raises:
///     IrError: The directory is not a valid dataset of this IR version.
///
/// Example:
///     >>> open_dataset(dataset_index(store, 'zuco1')['root'])['card']['id']
///     'zuco1'
#[pyfunction]
#[pyo3(signature = (path) -> "dict[str, object]")]
pub(crate) fn open_dataset(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
  let dataset = py.detach(move || Dataset::open(path)).map_err(to_py_ir)?;
  let record = with_root(serde_json::to_value(dataset.index()), dataset.dir())?;

  Ok(to_python(py, &record)?.unbind())
}

/// Reads the dataset index pinned as `dataset.<dataset>`, with each recording's artifact directory resolved.
///
/// Recordings are located here and checked when opened (`Recording.open`), so each is checked once.
///
/// Args:
///     store: The store holding the dataset.
///     dataset: The dataset id, such as `'zuco1'`.
///
/// Returns:
///     The dataset index with its directory as `root`, its key as `key`, and each recording's directory as `root`;
///     None if the dataset was never built into this store.
///
/// Raises:
///     IrError: The pinned index is corrupt or of another IR version, or one of its recordings is gone from the store.
///     IngestError: The dataset id has no adapter.
///     StoreError: The store cannot be read.
///
/// Example:
///     >>> index = dataset_index(store, 'zuco1')
///     >>> index['key'] == dict(store.pins())['dataset.zuco1']
///     True
#[pyfunction]
#[pyo3(signature = (store, dataset) -> "dict[str, object] | None")]
pub(crate) fn dataset_index(py: Python<'_>, store: &PyStore, dataset: &str) -> PyResult<Option<Py<PyAny>>> {
  let store: &Store = &store.inner;

  let opened = py.detach(|| -> Result<Option<_>, the::ingest::IngestError> {
    the::data::adapter(dataset)?;

    let Some((key, dataset)) = the::ingest::pinned_dataset(store, dataset)? else {
      return Ok(None);
    };

    let mut roots = Vec::with_capacity(dataset.index().recordings.len());

    for entry in &dataset.index().recordings {
      let artifact = store
        .get(&entry.key)?
        .ok_or_else(|| Error::invalid(dataset.dir(), format!("recording {} is not in the store", entry.key)))?;

      roots.push(artifact.dir);
    }

    Ok(Some((key, dataset, roots)))
  });

  let Some((key, dataset, roots)) = opened.map_err(crate::ingest::to_py_ingest)? else {
    return Ok(None);
  };

  let mut record = with_root(serde_json::to_value(dataset.index()), dataset.dir())?;
  record["key"] = key.to_hex().into();

  if let Some(recordings) = record["recordings"].as_array_mut() {
    for (entry, root) in recordings.iter_mut().zip(roots) {
      entry["root"] = root.to_string_lossy().into_owned().into();
    }
  }

  Ok(Some(to_python(py, &record)?.unbind()))
}

/// The content id of a text: a 64-bit hash of its level and its whitespace-normalised text, never 0.
///
/// Equal texts at one level get the same id in every recording and every dataset, which is what lets two subjects'
/// readings of one sentence, or one sentence in two datasets, be joined without comparing strings.
///
/// Args:
///     level: `'passage'`, `'sentence'`, `'word'`, `'label'`, `'character'` or `'phoneme'`.
///     text: The text.
///
/// Returns:
///     The id, as the `event_texts` table stores it.
///
/// Raises:
///     ValueError: The level is not one of the six.
///
/// Example:
///     >>> thought_embeddings.ir.content_id('sentence', 'The cat sat.') == thought_embeddings.ir.content_id(
///     ...     'sentence', ' The  cat sat. ')
///     True
#[pyfunction]
#[pyo3(signature = (
  level: "typing.Literal['passage', 'sentence', 'word', 'label', 'character', 'phoneme']",
  text,
) -> "int")]
pub(crate) fn content_id(level: &str, text: &str) -> PyResult<u64> {
  let level = Level::ALL
    .into_iter()
    .find(|candidate| candidate.name() == level)
    .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("unknown text level {level:?}")))?;

  Ok(ContentId::of(level, text).0)
}

/// The identity form of a text: whitespace runs collapsed to one space and trimmed, case and punctuation kept.
///
/// Args:
///     text: The text.
///
/// Returns:
///     The normalised text, as the IR stores it.
///
/// Example:
///     >>> thought_embeddings.ir.normalize('  The  cat\n sat. ')
///     'The cat sat.'
#[pyfunction]
pub(crate) fn normalize(text: &str) -> String {
  the::ir::normalize(text)
}
