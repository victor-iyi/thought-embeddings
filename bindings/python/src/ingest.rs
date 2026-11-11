//! `thought_embeddings.ingest`: the engine for any implemented dataset (fetch, build once, verify, source index).
//!
//! Nothing here names a dataset: each call looks the id up with [`the::data::adapter`] and hands the
//! adapter to the engine. The long calls ([`build`], [`fetch`], [`verify`]) run on a worker thread through
//! [`run_cancellable`], so Ctrl-C reaches Python within [`POLL`] and cancels the job cleanly.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;

use pyo3::exceptions::{PyException, PyRuntimeError};
use pyo3::prelude::*;
use the::ingest::{Adapter, Fetched, IngestError as Error, Options, ParityState, SourceIndex};
use the::store::{Cancel, Key, Store};

use crate::convert::to_python;
use crate::store::{PyStore, to_py};

// Short enough that Ctrl-C feels immediate, long enough that the waiting thread costs nothing.
/// How long the waiting thread blocks on the worker's result before it checks for a pending signal.
const POLL: Duration = Duration::from_millis(150);

// PyO3 records a signature default for the stubs only when it is a literal (a path renders as `...`), so the four
// `dataset = "zuco1"` defaults below spell the id out; this fails the build if `the_data::DEFAULT` moves without them.
const _: () = assert!(
  same_text(the::data::DEFAULT, "zuco1"),
  "the `dataset` defaults of build, fetch, verify and source_index must be the_data::DEFAULT"
);

/// Whether `a` and `b` are the same text, in a constant context.
const fn same_text(a: &str, b: &str) -> bool {
  let (a, b) = (a.as_bytes(), b.as_bytes());

  if a.len() != b.len() {
    return false;
  }

  let mut at = 0;

  while at < a.len() {
    if a[at] != b[at] {
      return false;
    }

    at += 1;
  }

  true
}

/// An error raised while ingesting a dataset: an unknown dataset id, a missing source folder, an unreadable or
/// malformed source file, a failed download, or a native artifact that does not hold together. Store failures raise
/// `StoreError` instead.
///
/// Example:
///     >>> try:
///     ...     thought_embeddings.ingest.build(store, 'zuco9')
///     ... except thought_embeddings.ingest.IngestError as error:
///     ...     print(type(error).__name__)
///     IngestError
// A class rather than `create_exception!`, so it is recorded in the library and appears in the generated stub.
#[pyclass(extends = PyException, module = "thought_embeddings.ingest", frozen)]
pub(crate) struct IngestError {
  /// The message `str(error)` returns.
  message: String,
}

#[pymethods]
impl IngestError {
  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(IngestError('no source folder'))
  ///     'no source folder'
  #[new]
  fn new(message: String) -> Self {
    Self { message }
  }

  /// The engine's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  fn __str__(&self) -> &str {
    &self.message
  }
}

/// Maps an engine error to its Python exception: store failures stay `StoreError`, IR failures `IrError`, and
/// everything else is an `IngestError` with the engine's message.
///
/// # Arguments
///
/// * `error` - The failure the engine or an adapter reported.
pub(crate) fn to_py_ingest(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    Error::Ir(error) => crate::ir::to_py_ir(error),
    other => PyErr::new::<IngestError, _>(other.to_string()),
  }
}

/// The source index as plain data, with each unit's native artifact directory added as `root` (`None` without one)
/// and the index's own key as `key`.
///
/// # Arguments
///
/// * `py` - The attached interpreter; released while the native artifacts are looked up.
/// * `store` - The store holding the index and its native artifacts.
/// * `key` - The source index artifact's key.
/// * `index` - The index read from that artifact.
///
/// # Errors
///
/// - `IngestError` if a unit's native artifact is no longer in the store (or was quarantined on lookup).
/// - `StoreError` if the store cannot be read.
fn source_record(py: Python<'_>, store: &Store, key: Key, index: &SourceIndex) -> PyResult<Py<PyAny>> {
  let dirs = py
    .detach(|| {
      index
        .units
        .iter()
        .map(|unit| match unit.native {
          Some(native) => Ok(Some(store.get(&native)?.map(|artifact| artifact.dir).ok_or(native))),
          None => Ok(None),
        })
        .collect::<Result<Vec<_>, the::store::StoreError>>()
    })
    .map_err(to_py)?;

  let mut roots = Vec::with_capacity(dirs.len());

  for (unit, dir) in index.units.iter().zip(dirs) {
    match dir {
      Some(Err(native)) => {
        return Err(PyErr::new::<IngestError, _>(format!(
          "{}: its native artifact {native} is not in the store; build the dataset again",
          unit.name
        )));
      }
      Some(Ok(dir)) => roots.push(Some(dir.to_string_lossy().into_owned())),
      None => roots.push(None),
    }
  }

  let mut record = serde_json::to_value(index).map_err(to_py)?;
  record["key"] = key.to_hex().into();

  if let Some(units) = record["units"].as_array_mut() {
    for (unit, root) in units.iter_mut().zip(roots) {
      unit["root"] = root.into();
    }
  }

  Ok(to_python(py, &record)?.unbind())
}

/// The adapter of dataset `dataset`.
///
/// # Arguments
///
/// * `dataset` - A dataset id, such as `zuco1`.
///
/// # Errors
///
/// An `IngestError` naming the implemented datasets if `dataset` has no adapter.
fn adapter(dataset: &str) -> PyResult<&'static dyn Adapter> {
  the::data::adapter(dataset).map_err(to_py_ingest)
}

/// Engine options for one call: `jobs` units at once (the machine's default when `None`, never fewer than one),
/// cancelled through `cancel`.
///
/// # Arguments
///
/// * `jobs` - The caller's `jobs` argument; `Some(0)` counts as one.
/// * `cancel` - The token [`run_cancellable`] fires on Ctrl-C; the options hold a clone of it.
fn options(jobs: Option<usize>, cancel: &Cancel) -> Options {
  Options {
    jobs: jobs.unwrap_or_else(the::ingest::default_jobs).max(1),
    cancel: cancel.clone(),
  }
}

/// Waits for a cancelled job to stop, so nothing is left half-written behind the caller.
///
/// A second Ctrl-C abandons the wait: the worker then finishes its current stage in the background, and its staging
/// directory is swept by the next run. A job that had already finished when the interrupt landed is logged, since
/// its result is published and pinned although the caller sees `KeyboardInterrupt`.
///
/// # Arguments
///
/// * `py` - The attached interpreter; released between signal checks.
/// * `what` - The job's name for the log, such as `build`.
/// * `inbox` - The receiving end of the worker's one-message channel.
///
/// # Returns
///
/// `true` once the worker has sent its result or gone, so joining it cannot block; `false` if a second signal
/// abandoned the wait.
fn wait_after_cancel<T>(py: Python<'_>, what: &str, mut inbox: Receiver<Result<T, Error>>) -> bool
where
  T: Send + 'static,
{
  loop {
    let (next, returned) = py.detach(move || (inbox.recv_timeout(POLL), inbox));
    inbox = returned;

    match next {
      Ok(Ok(_)) => {
        // Named under `the_py` so the event reaches the Python logger `thought_embeddings.py.ingest`.
        tracing::info!(
          target: "the_py::ingest",
          job = what,
          "the job had already finished and pinned its result before the interrupt"
        );

        return true;
      }
      Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => return true,
      Err(RecvTimeoutError::Timeout) => {
        if py.check_signals().is_err() {
          return false;
        }
      }
    }
  }
}

/// Runs `job` on a worker thread while this thread waits, checking for Ctrl-C every [`POLL`]; on an interrupt it
/// fires the job's [`Cancel`], waits for it to stop (see [`wait_after_cancel`]) and re-raises.
///
/// The interpreter is released while waiting, so other Python threads run, and signals are checked on the thread
/// that called, which is where Python delivers them.
///
/// # Arguments
///
/// * `py` - The attached interpreter of the calling (usually main) thread.
/// * `what` - The job's name, for the worker thread's name and for messages.
/// * `cancel` - The token `job` watches; fired on an interrupt.
/// * `job` - The work; it owns everything it reads, since it may outlive an abandoned wait.
///
/// # Errors
///
/// - The `KeyboardInterrupt` (or whatever the signal handler raised) if the wait was interrupted.
/// - `RuntimeError` if the worker thread cannot be started or dies without a result (a panic).
/// - The job's own error, mapped by [`to_py_ingest`].
fn run_cancellable<T, F>(py: Python<'_>, what: &'static str, cancel: &Cancel, job: F) -> PyResult<T>
where
  T: Send + 'static,
  F: FnOnce() -> Result<T, Error> + Send + 'static,
{
  let (outbox, mut inbox) = mpsc::sync_channel(1);

  let worker = std::thread::Builder::new()
    .name(format!("the-ingest-{what}"))
    .spawn(move || {
      // The receiver only goes away if the waiting thread is gone too; nothing is left to tell.
      let _ = outbox.send(job());
    })
    .map_err(|error| PyRuntimeError::new_err(format!("cannot start the {what} thread: {error}")))?;

  let outcome = loop {
    let (next, returned) = py.detach(move || (inbox.recv_timeout(POLL), inbox));
    inbox = returned;

    match next {
      Ok(result) => break Ok(result),
      Err(RecvTimeoutError::Timeout) => {
        if let Err(interrupt) = py.check_signals() {
          cancel.cancel();

          if wait_after_cancel(py, what, inbox) {
            // The worker has sent its result, so joining does not wait on work.
            let _ = py.detach(|| worker.join());
          }

          return Err(interrupt);
        }
      }
      Err(RecvTimeoutError::Disconnected) => {
        break Err(PyRuntimeError::new_err(format!(
          "the {what} thread stopped without a result"
        )));
      }
    }
  };

  // The thread has sent its result (or died), so joining does not wait on work.
  let _ = py.detach(|| worker.join());

  outcome?.map_err(to_py_ingest)
}

/// Downloads a dataset's published files into its source folder: in parallel, resumable, each checked against its
/// published checksum and fingerprinted as it streams in, so a later build never reads it twice.
///
/// The download runs on a worker thread; Ctrl-C cancels it as `build` describes, and a rerun resumes partial files.
///
/// Args:
///     store: The store whose source-fingerprint cache records each download.
///     dataset: The dataset id, such as `'zuco1'`.
///     source: Where the files go. Defaults to `<id>` under an absolute `$THE_DATA`, else under `res/data` in the
///         thought-embeddings workspace.
///     jobs: Downloads at once (at most 6; default: the available cores, fewer on a small-memory machine); 0 counts
///         as 1.
///
/// Returns:
///     What the fetch did: `root`, `downloaded` (bytes), `seconds`, and `files`, each with `path`, `bytes` and
///     `outcome` (`'present'`, `'downloaded'` or `'resumed'`).
///
/// Raises:
///     IngestError: The dataset has no adapter or names no remote source, a download fails or does not match its
///         checksum, or a file exists at another size than the published one.
///     StoreError: The store failed.
///     KeyboardInterrupt: The fetch was interrupted and cancelled.
///
/// Example:
///     >>> fetch(store, 'zuco1')['files'][0]['outcome']
///     'present'
#[pyfunction]
#[pyo3(signature = (store, dataset = "zuco1", source = None, jobs = None) -> "dict[str, object]")]
pub(crate) fn fetch(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  source: Option<PathBuf>,
  jobs: Option<usize>,
) -> PyResult<Py<PyAny>> {
  let adapter = adapter(dataset)?;

  let root = match source {
    Some(source) => source,
    None => {
      crate::anchor_workspace();
      the::ingest::source_dir(dataset)
    }
    .map_err(to_py_ingest)?,
  };

  let store = store.get().inner.clone();
  let cancel = Cancel::new();
  let options = options(jobs, &cancel);

  let summary = run_cancellable(py, "fetch", &cancel, move || {
    the::ingest::fetch(&store, adapter, &root, &options)
  })?;

  let outcome = |fetched: Fetched| match fetched {
    Fetched::Present => "present",
    Fetched::Downloaded => "downloaded",
    Fetched::Resumed => "resumed",
  };

  let record = serde_json::json!({
    "root": summary.root,
    "downloaded": summary.downloaded,
    "seconds": summary.elapsed.as_secs_f64(),
    "files": summary.files.iter().map(|f| serde_json::json!({
      "path": f.path, "bytes": f.bytes, "outcome": outcome(f.outcome),
    })).collect::<Vec<_>>(),
  });

  Ok(to_python(py, &record)?.unbind())
}

/// Compares every unit's native digest with an independent reader's reference digest (`<stem>.json`), on every core,
/// and republishes the source and dataset indexes, verified only if every unit passed.
///
/// Args:
///     store: The store holding the built dataset.
///     dataset: The dataset id, such as `'zuco1'`.
///     references: The reference-digest folder. Defaults to `<id>` under an absolute `$THE_PARITY`, else under
///         `res/parity` in the thought-embeddings workspace.
///     jobs: Units digested at once (default: the available cores, fewer on a small-memory machine); 0 counts as 1.
///
/// Returns:
///     `source` (the new source index key), `verified`, `checked`, `failed` and `missing` (units with no reference).
///
/// Raises:
///     IngestError: The dataset has no independent reader or was never built, the folder is missing or holds no
///         reference for any unit, or a reference was computed from another source file.
///     StoreError: The store failed.
///     KeyboardInterrupt: The check was interrupted and cancelled.
///
/// Example:
///     >>> verify(store, 'zuco1')['verified']
///     True
#[pyfunction]
#[pyo3(signature = (store, dataset = "zuco1", references = None, jobs = None) -> "dict[str, object]")]
pub(crate) fn verify(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  references: Option<PathBuf>,
  jobs: Option<usize>,
) -> PyResult<Py<PyAny>> {
  let adapter = adapter(dataset)?;

  let references = match references {
    Some(references) => references,
    None => {
      crate::anchor_workspace();
      the::ingest::default_parity(dataset)
    }
    .map_err(to_py_ingest)?,
  };

  let store = store.get().inner.clone();
  let cancel = Cancel::new();
  let options = options(jobs, &cancel);

  let summary = run_cancellable(py, "verify", &cancel, move || {
    the::ingest::verify(&store, adapter, &references, &options)
  })?;

  let record = serde_json::json!({
    "source": summary.source_key.to_hex(),
    "verified": summary.source.verified,
    "checked": summary.checked(),
    "failed": summary.failed(),
    "missing": summary.missing(),
  });

  Ok(to_python(py, &record)?.unbind())
}

/// Reads the pinned source index of a dataset without building anything.
///
/// Args:
///     store: The store to read.
///     dataset: The dataset id, such as `'zuco1'`.
///
/// Returns:
///     The source index: `key`, `dataset`, `native` (the native artifact kind), `verified` and `units`, each unit with
///     its native artifact directory as `root`; or `None` if the dataset was never built into this store.
///
/// Raises:
///     IngestError: The dataset id has no adapter, the index or one of its native artifacts cannot be read, or the
///         pinned index artifact is gone or failed verification.
///     StoreError: The store failed.
///
/// Example:
///     >>> source_index(store, 'zuco1') is None
///     True
#[pyfunction]
#[pyo3(signature = (store, dataset = "zuco1") -> "dict[str, object] | None")]
pub(crate) fn source_index(py: Python<'_>, store: &Bound<'_, PyStore>, dataset: &str) -> PyResult<Option<Py<PyAny>>> {
  // Checked first, so a mistyped id is an error rather than reading as "never built".
  adapter(dataset)?;

  let store = &store.get().inner;

  // A pin whose artifact is gone or failed verification is `LostIndex`, an `IngestError`, never "not built".
  let pinned = py
    .detach(|| the::ingest::pinned_source(store, dataset))
    .map_err(to_py_ingest)?;

  let Some((key, index)) = pinned else {
    return Ok(None);
  };

  source_record(py, store, key, &index).map(Some)
}

/// The source gate, shared with Rust: raises unless `verified` is set and every unit's parity state is `'pass'`.
///
/// Args:
///     verified: The index's `verified` flag.
///     files: Each unit's name and parity state (`'unchecked'`, `'pass'` or `'fail'`).
///
/// Raises:
///     IngestError: The index is unverified, naming how many units are unchecked and which failed, or a state is
///         not one of the three.
///
/// Example:
///     >>> require_verified(True, [('resultsZAB_NR.mat', 'pass')])
#[pyfunction]
#[pyo3(signature = (verified, files) -> "None")]
pub(crate) fn require_verified(verified: bool, files: Vec<(String, String)>) -> PyResult<()> {
  let states = files
    .into_iter()
    .map(|(name, state)| Ok((name, state.parse::<ParityState>()?)))
    .collect::<Result<Vec<_>, Error>>()
    .map_err(to_py_ingest)?;

  the::ingest::require_verified(verified, states.iter().map(|(name, state)| (name.as_str(), *state)))
    .map_err(to_py_ingest)
}

/// Dumps any MAT v5 file's schema: every path pattern with its classes, storage types, dims and counts.
///
/// Struct arrays are read one element at a time, so memory stays bounded by one element however large the file.
///
/// Args:
///     path: The `.mat` file.
///
/// Returns:
///     `header`, `bytes` and `variables`; each variable has `name`, `class`, `dims`, `compressed`, `stored_bytes`,
///     `paths` (one record per path pattern) and `field_sets`.
///
/// Raises:
///     IngestError: The file is not a MAT v5 file or is malformed.
///
/// Example:
///     >>> schema = probe('resultsZAB_NR.mat')
///     >>> schema['variables'][0]['name']
///     'sentenceData'
#[pyfunction]
#[pyo3(signature = (path) -> "dict[str, object]")]
pub(crate) fn probe(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
  let probe = py.detach(move || the::ingest::probe(path)).map_err(to_py_ingest)?;
  let record = serde_json::to_value(&probe).map_err(to_py)?;

  Ok(to_python(py, &record)?.unbind())
}

/// Builds a dataset into the store, once: every unit's native parse (each source byte read once), its lowering to
/// THE-IR, the source and dataset indexes, and the pins `source.<dataset>` and `dataset.<dataset>`.
///
/// Every stage is a store artifact, so a rerun on an unchanged source does no work. The build runs on a worker
/// thread while this call waits, checking for Ctrl-C every 150 ms; on `KeyboardInterrupt` units in flight stop and
/// leave nothing behind, finished units stay published, and the interrupt is re-raised (a second Ctrl-C stops
/// waiting). `thought_embeddings.ingest.build` wraps this and returns the dataset as `thought_embeddings.ir.Dataset`.
///
/// Args:
///     store: The store to build into.
///     dataset: The dataset id, such as `'zuco1'`.
///     source: The dataset's folder. Defaults to `<id>` under an absolute `$THE_DATA`, else under `res/data` in the
///         thought-embeddings workspace.
///     jobs: Units run at once (default: the available cores, fewer on a small-memory machine); 0 counts as 1.
///     fetch: Download whatever the source folder lacks first, as `fetch` does.
///
/// Returns:
///     What the build did: `dataset`, `key` (the dataset index), `source` (the source index), `parsed` and
///     `lowered` (units done by this run), `nothing_done`, `capabilities`, and `unmet`: capabilities
///     `datasets/registry.toml` expects that the lowered data does not give.
///
/// Raises:
///     IngestError: The dataset has no adapter, its source is missing, a download fails, or a file cannot be read.
///     StoreError: The store failed.
///     KeyboardInterrupt: The build was interrupted and cancelled.
///
/// Example:
///     >>> build(store, 'zuco1')['nothing_done']
///     True
#[pyfunction]
#[pyo3(signature = (store, dataset = "zuco1", source = None, jobs = None, fetch = false) -> "dict[str, object]")]
pub(crate) fn build(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  source: Option<PathBuf>,
  jobs: Option<usize>,
  fetch: bool,
) -> PyResult<Py<PyAny>> {
  let adapter = adapter(dataset)?;

  let source = match source {
    Some(source) => source,
    None if fetch => {
      crate::anchor_workspace();
      the::ingest::source_dir(dataset)
    }
    .map_err(to_py_ingest)?,
    None => {
      crate::anchor_workspace();
      the::ingest::default_source(dataset)
    }
    .map_err(to_py_ingest)?,
  };

  let store = store.get().inner.clone();
  let cancel = Cancel::new();
  let options = options(jobs, &cancel);

  let summary = run_cancellable(py, "build", &cancel, move || {
    if fetch {
      the::ingest::fetch(&store, adapter, &source, &options)?;
    }

    the::ingest::build(&store, adapter, &source, &options)
  })?;

  let unmet = the::data::registry::unmet(&summary.dataset, summary.capabilities()).map_err(to_py_ingest)?;

  let record = serde_json::json!({
    "dataset": summary.dataset,
    "key": summary.key.to_hex(),
    "source": summary.source_key.to_hex(),
    "parsed": summary.parsed(),
    "lowered": summary.lowered(),
    "nothing_done": summary.nothing_done(),
    "capabilities": summary.capabilities(),
    "unmet": unmet,
  });

  Ok(to_python(py, &record)?.unbind())
}
