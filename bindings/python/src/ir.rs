//! `thought_embeddings.ir`: THE-IR datasets and recordings, opened and checked in Rust, mapped by NumPy in Python.
//!
//! Opening a recording here runs every invariant check of [`the::ir::Recording::open`] once; the
//! Python layer then maps the checked tables with NumPy and never re-validates them. Records cross as plain `dict`s
//! (see [`crate::convert::to_python`]) with each artifact's directory added as `root`.

use std::path::{Path, PathBuf};

use pyo3::prelude::*;
use rayon::prelude::*;
use the::ir::{
  Capability, ContentId, Dataset, DatasetIndex, IrError as Error, Level, Recording, RecordingEntry, Requirement,
};
use the::store::{Cancel, Key, Store};

use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::convert::to_python;
use crate::error::native_error;
use crate::ingest::to_py_ingest;
use crate::store::{PyStore, artifact_dirs, to_py};
use crate::task::{PyTask, start_thread};

native_error! {
  /// An error raised while reading THE-IR.
  ///
  /// Raised for a recording or dataset that breaks an invariant (a span out of order, an extent past its span, a
  /// text id that does not hash from its text), for another IR version, and for a pinned dataset whose recordings
  /// are gone from the store. Store failures raise `StoreError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     thought_embeddings.ir.open_recording(tempfile.mkdtemp())
  ///     ... except thought_embeddings.ir.IrError as error:
  ///     ...     print(type(error).__name__)
  ///     IrError
  IrError in "thought_embeddings.ir";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(IrError('span out of order'))
  ///     'span out of order'
  new;

  /// The reader's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps an IR error to its Python exception: a store failure stays a `StoreError`, anything else is an `IrError`.
pub(crate) fn to_py_ir(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    other => PyErr::new::<IrError, _>(other.to_string()),
  }
}

/// A description serialised to a JSON object, with `dir`, the artifact directory it was read from, added as its `root`.
///
/// `description` is a recording's meta or a dataset's index, already serialised; it must be a JSON object.
///
/// # Errors
///
/// A `StoreError` carrying the serialiser's message if serialising failed.
fn with_root(description: serde_json::Result<serde_json::Value>, dir: &Path) -> PyResult<serde_json::Value> {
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
  // Serialising needs no interpreter either, so it stays in the released section with the open.
  let record = py.detach(move || {
    let recording = Recording::open(path).map_err(to_py_ir)?;

    with_root(serde_json::to_value(recording.meta()), recording.dir())
  })?;

  Ok(to_python(py, &record)?.unbind())
}

/// Opens several recording directories on all cores in one call, and checks every invariant of each.
///
/// Each path is what `open_recording` takes; the answers come back in the order of `paths`. There is no `cancel=`:
/// opening a recording takes no token.
///
/// Args:
///     paths: The recordings' directories.
///
/// Returns:
///     One description per path, as `open_recording` returns it.
///
/// Raises:
///     IrError: A directory is not a valid recording of this IR version; the lowest-index one is reported.
///     StoreError: A table could not be mapped.
///
/// Example:
///     >>> [meta['id']['subject'] for meta in open_recordings([entry['root'] for entry in index['recordings']])]
///     ['ZAA', 'ZAB']
#[pyfunction]
#[pyo3(signature = (paths: "typing.Sequence[str | PathLike[str]]") -> "list[dict[str, object]]")]
pub(crate) fn open_recordings(py: Python<'_>, paths: Vec<PathBuf>) -> PyResult<Py<PyAny>> {
  let records = py.detach(move || {
    // Each open checks one recording on its own, so the opens run side by side; the lowest failing index is reported.
    let opened: Vec<PyResult<serde_json::Value>> = paths
      .into_par_iter()
      .map(|path| {
        let recording = Recording::open(path).map_err(to_py_ir)?;

        with_root(serde_json::to_value(recording.meta()), recording.dir())
      })
      .collect();

    opened.into_iter().collect::<PyResult<Vec<_>>>()
  })?;

  Ok(to_python(py, &serde_json::Value::Array(records))?.unbind())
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
  let record = py.detach(move || {
    let dataset = Dataset::open(path).map_err(to_py_ir)?;

    with_root(serde_json::to_value(dataset.index()), dataset.dir())
  })?;

  Ok(to_python(py, &record)?.unbind())
}

/// A dataset index as Python reads it: its key as `key`, its directory as `root`, and each recording's artifact
/// directory as that entry's `root`.
///
/// Every recording is found and verified in the store, on every core unless the store has a remote tier (see
/// [`artifact_dirs`]). It needs no interpreter, so it runs on a worker thread.
///
/// `index` is the index read from the artifact `key`, which the caller found at `dir`. Firing `cancel` stops the
/// lookups early.
///
/// # Errors
///
/// - `IrError` if a recording is not in the store.
/// - `StoreError` if the store cannot be read or the lookup was cancelled.
pub(crate) fn dataset_record(
  store: &Store,
  key: Key,
  index: &DatasetIndex,
  dir: &Path,
  cancel: &Cancel,
) -> PyResult<serde_json::Value> {
  tracing::debug!(
    target: "the_py::ir",
    dataset = %index.card.id,
    recordings = index.recordings.len(),
    "locating the dataset's recordings in the store"
  );

  let keys: Vec<Key> = index.recordings.iter().map(|entry| entry.key).collect();
  let mut dirs = artifact_dirs(store, &keys, cancel).map_err(to_py)?.into_iter();

  // `dirs` holds one answer per recording, in the index's order.
  dataset_record_at(key, index, dir, |_| dirs.next().flatten())
}

/// A dataset index as [`dataset_record`] gives it, from directories the caller already holds.
///
/// `recording_dir` answers where one recording's artifact is, or `None` if it is not held. A build passes the
/// directories it has just published to, so nothing is looked up in the store a second time.
///
/// # Errors
///
/// `IrError` naming the first recording `recording_dir` has no directory for.
pub(crate) fn dataset_record_at(
  key: Key,
  index: &DatasetIndex,
  dir: &Path,
  mut recording_dir: impl FnMut(&RecordingEntry) -> Option<PathBuf>,
) -> PyResult<serde_json::Value> {
  let mut record = with_root(serde_json::to_value(index), dir)?;
  record["key"] = key.to_hex().into();

  if let Some(recordings) = record["recordings"].as_array_mut() {
    for (entry, listed) in recordings.iter_mut().zip(&index.recordings) {
      let root = recording_dir(listed).ok_or_else(|| {
        to_py_ir(Error::invalid(
          dir,
          format!("recording {} is not in the store", listed.key),
        ))
      })?;

      entry["root"] = root.to_string_lossy().into_owned().into();
    }
  }

  Ok(record)
}

/// The body of `dataset_index` and `start_dataset_index`: the pinned index read and every recording located.
fn locating(
  store: Store,
  dataset: String,
) -> impl FnOnce(&Cancel) -> PyResult<Option<serde_json::Value>> + Send + 'static {
  move |cancel: &Cancel| {
    let Some((key, pinned)) = the::ingest::pinned_dataset(&store, &dataset).map_err(to_py_ingest)? else {
      // Nothing is pinned under the id. A mistyped id is an error rather than reading as "never built"; a dataset
      // lowered by an adapter this build does not list is read above, by its pin alone.
      the::data::adapter(&dataset).map_err(to_py_ingest)?;

      return Ok(None);
    };

    dataset_record(&store, key, pinned.index(), pinned.dir(), cancel).map(Some)
  }
}

/// Reads the dataset index pinned as `dataset.<dataset>`, with each recording's artifact directory resolved.
///
/// Recordings are located here, on every core, and checked when opened (`Recording.open`), so each is checked once.
/// The lookup runs on a worker thread while this call waits, so Ctrl-C stops it: on a copied store every artifact is
/// hashed again on first use, which can take a while.
///
/// Args:
///     store: The store holding the dataset.
///     dataset: The dataset id, such as `'zuco1'`.
///     cancel: Stops the lookup when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The dataset index with its directory as `root`, its key as `key`, and each recording's directory as `root`;
///     None if the dataset was never built into this store.
///
/// Raises:
///     IrError: The pinned index is corrupt or of another IR version, or one of its recordings is gone from the store.
///     IngestError: Nothing is pinned under the id and no adapter implements it (a mistyped id).
///     StoreError: The store cannot be read, or the lookup was stopped.
///     KeyboardInterrupt: The lookup was interrupted.
///
/// Example:
///     >>> index = dataset_index(store, 'zuco1')
///     >>> index['key'] == dict(store.pins())['dataset.zuco1']
///     True
#[pyfunction]
#[pyo3(signature = (store, dataset, *, cancel = None) -> "dict[str, object] | None")]
pub(crate) fn dataset_index(
  py: Python<'_>,
  store: &PyStore,
  dataset: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Option<Py<PyAny>>> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (locating(store.inner.clone(), dataset.to_owned()), cancel.clone());

  let record = run_cancellable(py, "dataset-index", &cancel, std::convert::identity, move || {
    body(&watch)
  })?;

  record.map(|record| Ok(to_python(py, &record)?.unbind())).transpose()
}

/// Starts `dataset_index` and returns its `Task` at once: the recordings are located on a Task thread.
///
/// It takes `dataset_index`'s arguments and its result is `dataset_index`'s, from the running loop.
///
/// Args:
///     store: The store holding the dataset.
///     dataset: The dataset id, such as `'zuco1'`.
///     cancel: Stops the lookup when fired.
///
/// Returns:
///     The Task, whose result is the index `dataset_index` returns, or None.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, dataset, *, cancel = None))]
pub(crate) fn start_dataset_index(
  py: Python<'_>,
  store: &PyStore,
  dataset: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = locating(store.inner.clone(), dataset.to_owned());

  start_thread(py, "dataset-index", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let record = body(cancel)?.unwrap_or(serde_json::Value::Null);

    Ok(crate::task::json(record))
  })
}

/// The requirements a dataset with `capabilities` does not meet, by the rule the Rust crates use.
///
/// An entry is one capability's dotted name, or several joined by `|` of which any one will do; spaces around a
/// name are ignored. An entry that names something that is not a capability is reported unmet, so a mistyped
/// requirement never passes.
///
/// Args:
///     capabilities: The capabilities the dataset has, by dotted name; a name that is not a capability is ignored.
///     required: The requirements, as an experiment's `requires` lists them.
///
/// Returns:
///     The entries of `required` that are not met, in order, as written.
///
/// Example:
///     >>> unmet(['text.word', 'neural.fixation'], ['text.word | text.label', 'neural.trial'])
///     ['neural.trial']
#[pyfunction]
pub(crate) fn unmet(capabilities: Vec<String>, required: Vec<String>) -> Vec<String> {
  let have: Vec<Capability> = capabilities
    .into_iter()
    .filter_map(|name| Capability::from_name(&name))
    .collect();

  required
    .into_iter()
    .filter(|entry| !Requirement::parse(entry).is_ok_and(|requirement| requirement.met_by(&have)))
    .collect()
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
  let level = Level::from_name(level)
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
