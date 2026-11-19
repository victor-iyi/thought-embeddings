//! `thought_embeddings.dash`: the dashboard served from this process, a snapshot of it as one file, and the kit the
//! notebook rendering of runs, plans and scorecards draws with.
//!
//! The server runs on threads of the extension until it is stopped; Python only holds its handle.

pub(crate) mod html;

use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Mutex;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use the::dash::error::DashError as Error;
use the::dash::{DashOptions, Dashboard, HostInfo, Selection};
use the::store::{Cancel, Store};

use crate::cancel::run_cancellable;
use crate::compute::{process_settings, to_py_compute};
use crate::convert;
use crate::error::native_error;
use crate::store::{PyStore, to_py};
use crate::train::to_py_train_as;

native_error! {
  /// An error raised by the dashboard.
  ///
  /// Raised for an address that cannot be bound, a server thread that fails, and a snapshot whose selection names
  /// nothing or whose file cannot be written.
  ///
  /// Store failures raise `StoreError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     dash.snapshot(store, 'page.html', runs=['nothing-here'])
  ///     ... except thought_embeddings.dash.DashError as error:
  ///     ...     print('nothing-here' in str(error))
  ///     True
  DashError in "thought_embeddings.dash";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(DashError('port taken'))
  ///     'port taken'
  new;

  /// The dashboard's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps a dashboard error to its Python exception: store failures keep their own class.
fn to_py_dash(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    other => PyErr::new::<DashError, _>(other.to_string()),
  }
}

/// What this process tells the dashboard it cannot compute: the library's host description, with the package's
/// version.
///
/// # Errors
///
/// `StoreError` when the process's tuning folder cannot be created or read, or `cancel` fires.
fn host(store: &Store, cancel: &Cancel) -> PyResult<HostInfo> {
  let settings = process_settings(Some(store)).map_err(to_py_compute)?;

  the::host_info(env!("CARGO_PKG_VERSION"), &settings, cancel)
    .map_err(|error| to_py_train_as(error, PyErr::new::<DashError, _>))
}

/// The server's options: the address, and the `the` binary a resumed run starts as, found on `PATH`, since this
/// process's own executable is the Python interpreter.
///
/// # Errors
///
/// `ValueError` when `bind` is not an IP address.
fn options(bind: &str, port: u16, control: bool) -> PyResult<DashOptions> {
  let bind: IpAddr = bind
    .parse()
    .map_err(|_| PyValueError::new_err(format!("{bind:?} is not an IP address")))?;

  Ok(DashOptions {
    bind,
    port,
    control,
    exe: Some(PathBuf::from("the")),
    ..DashOptions::default()
  })
}

/// A dashboard served from this process: its URL, and `stop`. A context manager that stops it on exit.
///
/// Example:
///     >>> with dash.serve(store, port=0) as served:
///     ...     served.url.startswith('http://127.0.0.1:')
///     True
#[pyclass(name = "Dashboard", module = "thought_embeddings.dash", frozen)]
pub(crate) struct PyDashboard {
  /// The URL to open.
  url: String,
  /// The server, until it is stopped.
  server: Mutex<Option<Dashboard>>,
}

#[pymethods]
impl PyDashboard {
  /// The URL to open: the bound address, with the token off loopback.
  #[getter]
  fn url(&self) -> String {
    self.url.clone()
  }

  /// Whether the server still runs.
  #[getter]
  fn running(&self) -> bool {
    self
      .server
      .lock()
      .unwrap_or_else(std::sync::PoisonError::into_inner)
      .is_some()
  }

  /// Stops accepting, ends every event stream and waits for the server's threads; a second call does nothing.
  ///
  /// Raises:
  ///     DashError: A thread of the server failed.
  fn stop(&self, py: Python<'_>) -> PyResult<()> {
    let server = self
      .server
      .lock()
      .unwrap_or_else(std::sync::PoisonError::into_inner)
      .take();

    match server {
      Some(server) => py.detach(move || server.stop().map_err(to_py_dash)),
      None => Ok(()),
    }
  }

  /// The dashboard, for a `with` block.
  ///
  /// Returns:
  ///     This dashboard.
  fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
    slf
  }

  /// Stops the server when the `with` block ends.
  ///
  /// Args:
  ///     kind: The exception's class, if one is leaving the block.
  ///     value: The exception, if any.
  ///     traceback: Its traceback, if any.
  ///
  /// Returns:
  ///     False: an exception leaving the block goes on.
  #[pyo3(signature = (kind: "type[BaseException] | None", value: "BaseException | None", traceback: "object"))]
  fn __exit__(
    &self,
    py: Python<'_>,
    kind: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
    traceback: &Bound<'_, PyAny>,
  ) -> PyResult<bool> {
    let _ = (kind, value, traceback);
    self.stop(py)?;

    Ok(false)
  }

  /// The dashboard as Python would spell a summary of it.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Dashboard(url={}, running={})",
      convert::repr(py, &self.url)?,
      convert::repr(py, self.running())?
    ))
  }
}

/// Serves the dashboard on this store from threads of this process, and returns at once.
///
/// Off loopback every request needs the token the URL carries, and pause, resume, stop and seal are refused. A
/// stopped run is resumed by starting the `the` binary found on `PATH`.
///
/// Args:
///     store: The store, read only except for the requests sent to runs.
///     bind: The address to bind.
///     port: The port; 0 for a free one.
///     control: Whether pause, resume, stop and seal are served.
///
/// Returns:
///     The running dashboard.
///
/// Raises:
///     ValueError: `bind` is not an IP address.
///     DashError: The address cannot be bound, or a server thread cannot start.
///     StoreError: The store failed.
///
/// Example:
///     >>> served = _native.dash.serve(store, port=0)
///     >>> served.stop()
#[pyfunction]
#[pyo3(signature = (store, *, bind = "127.0.0.1", port = 7878, control = true))]
pub(crate) fn serve(py: Python<'_>, store: &PyStore, bind: &str, port: u16, control: bool) -> PyResult<PyDashboard> {
  let options = options(bind, port, control)?;
  let store = store.inner.clone();
  let cancel = Cancel::new();
  let watch = cancel.clone();

  // Describing the host resolves the compute settings and probes the devices, which can take seconds on a GPU.
  let server = run_cancellable(py, "dash-serve", &cancel, std::convert::identity, move || {
    let host = host(&store, &watch)?;

    the::dash::serve(&store, host, &options).map_err(to_py_dash)
  })?;

  Ok(PyDashboard {
    url: server.url().to_owned(),
    server: Mutex::new(Some(server)),
  })
}

/// Writes a snapshot of the dashboard to one HTML file that opens offline, and keeps it as a store artifact.
///
/// The snapshot holds every answer the pages of the selected runs (or of a plan's runs and matrix) read. A second
/// snapshot of the same answers is the stored file, copied to `path`.
///
/// Args:
///     store: The store.
///     path: The HTML file to write.
///     plan: Every run of this plan, named by its pin or a prefix of its key.
///     runs: These runs, each named by key, unique prefix or name; none when None.
///
/// Returns:
///     The file written.
///
/// Raises:
///     ValueError: Neither a plan nor a run is named, or both are.
///     DashError: The selection names nothing, or the file cannot be written.
///     StoreError: The store failed.
///     KeyboardInterrupt: The snapshot was interrupted; nothing was kept.
///
/// Example:
///     >>> _native.dash.snapshot(store, 'page.html', runs=[run.key]).name
///     'page.html'
#[pyfunction]
#[pyo3(signature = (store, path, *, plan = None, runs: "typing.Sequence[str] | None" = None))]
pub(crate) fn snapshot(
  py: Python<'_>,
  store: &PyStore,
  path: PathBuf,
  plan: Option<String>,
  runs: Option<Vec<String>>,
) -> PyResult<PathBuf> {
  let runs = runs.unwrap_or_default();
  let selection = match (plan, runs.is_empty()) {
    (Some(plan), true) => Selection::Plan(plan),
    (None, false) => Selection::Runs(runs),
    (Some(_), false) => return Err(PyValueError::new_err("name a plan or runs, not both")),
    (None, true) => return Err(PyValueError::new_err("name a plan, or at least one run")),
  };

  let store = store.inner.clone();
  let options = options("127.0.0.1", 0, false)?;
  let written = path.clone();
  let cancel = Cancel::new();
  let watch = cancel.clone();

  run_cancellable(py, "dash-snapshot", &cancel, std::convert::identity, move || {
    let host = host(&store, &watch)?;

    the::dash::snapshot(&store, host, &options, &selection, &written, &watch).map_err(to_py_dash)
  })?;

  Ok(path)
}

/// The dashboard kit a notebook draws score bars with.
///
/// It holds the score-bar module and the modules it imports, and the stylesheets, as the dashboard embeds them.
///
/// Returns:
///     A record: `modules` (each file name and its text, in import order) and `css` (the stylesheets, their root
///     tokens scoped to the rendering's box).
///
/// Example:
///     >>> 'scoreBar' in _native.dash._kit()['modules']['scorebar.js']
///     True
#[pyfunction(name = "_kit")]
#[pyo3(signature = () -> "dict[str, object]")]
pub(crate) fn kit(py: Python<'_>) -> PyResult<Py<PyAny>> {
  let modules = PyDict::new(py);

  for (name, source) in html::modules() {
    modules.set_item(name, source)?;
  }

  let found = PyDict::new(py);
  found.set_item("modules", modules)?;
  found.set_item("css", html::stylesheet())?;

  Ok(found.into_any().unbind())
}
