//! `zte.ingest`: the corpus parsed into the store once, and the layout constants its NPY readers need.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;

use pyo3::exceptions::{PyException, PyRuntimeError};
use pyo3::prelude::*;
use zte::ingest::{CorpusIndex, IngestError as Error, Options, ParityState, ParseSummary};
use zte::store::{Cancel, Store};

use crate::convert::to_python;
use crate::store::{PyStore, to_py};

/// The environment variable naming the corpus folder when `corpus` is not given, as for `zte-rs ingest parse`.
const CORPUS_ENV: &str = "ZTE_CORPUS";

/// What the parse worker sends back.
type ParseResult = Result<ParseSummary, Error>;

// Short enough that Ctrl-C feels immediate, long enough that the waiting thread costs nothing.
const POLL: Duration = Duration::from_millis(150);

/// An error raised while ingesting the corpus: an unreadable or malformed `.mat` file, a missing corpus folder, or an
/// L2 artifact that does not hold together. Store failures raise `StoreError` instead.
///
/// Example:
///     >>> try:
///     ...     zte.ingest.probe('notes.txt')
///     ... except zte.ingest.IngestError as error:
///     ...     print(error)
// A class rather than `create_exception!`, so it is recorded in the library and appears in the generated stub.
#[pyclass(extends = PyException, module = "zte.ingest", frozen)]
pub(crate) struct IngestError {
  message: String,
}

#[pymethods]
impl IngestError {
  #[new]
  fn new(message: String) -> Self {
    Self { message }
  }

  fn __str__(&self) -> &str {
    &self.message
  }
}

fn to_py_ingest(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    other => PyErr::new::<IngestError, _>(other.to_string()),
  }
}

/// The corpus index as plain data, with each file's L2 artifact directory added as `root`.
fn index_record(py: Python<'_>, store: &Store, key: zte::store::Key, index: &CorpusIndex) -> PyResult<Py<PyAny>> {
  let dirs = py
    .detach(|| {
      index
        .files
        .iter()
        .map(|file| Ok(store.get(&file.l2)?.map(|artifact| artifact.dir)))
        .collect::<Result<Vec<_>, zte::store::StoreError>>()
    })
    .map_err(to_py)?;
  let mut roots = Vec::with_capacity(dirs.len());
  for (file, dir) in index.files.iter().zip(dirs) {
    let dir = dir.ok_or_else(|| {
      PyErr::new::<IngestError, _>(format!(
        "{}: its L2 artifact {} is not in the store; parse the corpus again",
        file.name, file.l2
      ))
    })?;
    roots.push(dir);
  }

  let mut record = serde_json::to_value(index).map_err(to_py)?;
  record["key"] = key.to_hex().into();
  if let Some(files) = record["files"].as_array_mut() {
    for (file, root) in files.iter_mut().zip(roots) {
      file["root"] = root.to_string_lossy().into_owned().into();
    }
  }

  Ok(to_python(py, &record)?.unbind())
}

/// Waits for a cancelled parse to stop, so nothing is left half-written behind the caller; `false` if abandoned.
///
/// Note:
///     A second Ctrl-C abandons the wait: the worker then finishes its current stage in the background, and its
///     staging directory is swept by the next parse. A parse that had already finished when the interrupt landed is
///     logged, since its index is published and pinned although the caller sees `KeyboardInterrupt`.
fn wait_after_cancel(py: Python<'_>, mut inbox: Receiver<ParseResult>) -> bool {
  loop {
    let (next, returned) = py.detach(move || (inbox.recv_timeout(POLL), inbox));
    inbox = returned;
    match next {
      Ok(Ok(summary)) => {
        // Named under `zte_py` so the event reaches the Python logger `zte.py.ingest`, not the crate's `_zte`.
        tracing::info!(
          target: "zte_py::ingest",
          key = %summary.key,
          "the parse had already finished and pinned the corpus index before the interrupt"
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

/// Parses every `results<SUBJECT>_<TASK>.mat` file of a corpus into the store, once, and pins the corpus index.
///
/// The work runs on a worker thread; this call waits for it, checking for Ctrl-C every 150 ms. On
/// `KeyboardInterrupt` the parse is cancelled, files in flight stop at their next sentence and leave nothing behind,
/// and the interrupt is re-raised; a second Ctrl-C stops waiting for the files in flight. Finished files stay
/// published, so a rerun parses only the rest. If the parse had already finished, its index stays pinned and an INFO
/// event says so. `zte.ingest.parse` wraps this and returns a typed `CorpusIndex`.
///
/// Args:
///     store: The store to parse into.
///     corpus: The corpus folder (or its `Matlab files` sub-folder). Defaults to `$ZTE_CORPUS`.
///     jobs: Files parsed at once (default: the available cores, fewer on a small-memory machine); 0 counts as 1.
///
/// Returns:
///     The corpus index: `key`, `layout` and `files`, each file with its L2 artifact directory as `root`.
///
/// Raises:
///     IngestError: No corpus was given, it holds no results file, or a file cannot be parsed.
///     StoreError: The store failed.
///     KeyboardInterrupt: The parse was interrupted and cancelled.
///
/// Example:
///     >>> record = parse_index(store, 'zuco_extracted', jobs=4)
///     >>> len(record['files'])
///     36
#[pyfunction]
#[pyo3(signature = (store, corpus = None, jobs = None) -> "dict[str, object]")]
pub(crate) fn parse_index(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  corpus: Option<PathBuf>,
  jobs: Option<usize>,
) -> PyResult<Py<PyAny>> {
  let Some(corpus) = corpus.or_else(|| std::env::var_os(CORPUS_ENV).map(PathBuf::from)) else {
    return Err(PyErr::new::<IngestError, _>(format!(
      "no corpus folder: pass corpus= or set {CORPUS_ENV}"
    )));
  };
  let store = store.get().inner.clone();
  let cancel = Cancel::new();
  let options = Options {
    jobs: jobs.unwrap_or_else(zte::ingest::default_jobs).max(1),
    cancel: cancel.clone(),
  };

  let (outbox, mut inbox) = mpsc::sync_channel(1);
  let worker_store = store.clone();
  let worker = std::thread::Builder::new()
    .name("zte-ingest-parse".to_owned())
    .spawn(move || {
      // The receiver only goes away if the waiting thread is gone too; nothing is left to tell.
      let _ = outbox.send(zte::ingest::parse(&worker_store, &corpus, &options));
    })
    .map_err(|error| PyRuntimeError::new_err(format!("cannot start the parse thread: {error}")))?;

  let outcome = loop {
    let (next, returned) = py.detach(move || (inbox.recv_timeout(POLL), inbox));
    inbox = returned;
    match next {
      Ok(result) => break Ok(result),
      Err(RecvTimeoutError::Timeout) => {
        if let Err(interrupt) = py.check_signals() {
          cancel.cancel();
          if wait_after_cancel(py, inbox) {
            // The worker has sent its result, so joining does not wait on work.
            let _ = py.detach(|| worker.join());
          }
          return Err(interrupt);
        }
      }
      Err(RecvTimeoutError::Disconnected) => {
        break Err(PyRuntimeError::new_err("the parse thread stopped without a result"));
      }
    }
  };
  // The thread has sent its result (or died), so joining does not wait on work.
  let _ = py.detach(|| worker.join());

  let summary = outcome?.map_err(to_py_ingest)?;

  index_record(py, &store, summary.key, &summary.index)
}

/// Reads the pinned corpus index without parsing anything.
///
/// Args:
///     store: The store to read.
///
/// Returns:
///     The corpus index as `parse_index` returns it, or `None` if no corpus has been parsed into this store.
///
/// Raises:
///     IngestError: The index or one of its L2 artifacts cannot be read, or the pinned index artifact is gone or
///         failed verification.
///     StoreError: The store failed.
///
/// Example:
///     >>> pinned_index(store) is None
///     True
#[pyfunction]
#[pyo3(signature = (store) -> "dict[str, object] | None")]
pub(crate) fn pinned_index(py: Python<'_>, store: &Bound<'_, PyStore>) -> PyResult<Option<Py<PyAny>>> {
  let store = &store.get().inner;
  // A pin whose artifact is gone or failed verification is `LostIndex`, an `IngestError`, never "not parsed".
  let pinned = py.detach(|| zte::ingest::pinned_index(store)).map_err(to_py_ingest)?;
  let Some((key, index)) = pinned else {
    return Ok(None);
  };

  index_record(py, store, key, &index).map(Some)
}

/// The corpus gate, shared with Rust: raises unless `verified` is set and every file's parity state is `'pass'`.
///
/// Args:
///     verified: The index's `verified` flag.
///     files: Each file's name and parity state (`'unchecked'`, `'pass'` or `'fail'`).
///
/// Raises:
///     IngestError: The index is unverified, naming how many files are unchecked and which failed, or a state is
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

  zte::ingest::require_verified(verified, states.iter().map(|(name, state)| (name.as_str(), *state)))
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
  let probe = py.detach(move || zte::ingest::probe(path)).map_err(to_py_ingest)?;
  let record = serde_json::to_value(&probe).map_err(to_py)?;

  Ok(to_python(py, &record)?.unbind())
}
