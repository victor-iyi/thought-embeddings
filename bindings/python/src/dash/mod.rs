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

use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::compute::{process_settings, to_py_compute};
use crate::convert;
use crate::error::native_error;
use crate::store::{PyStore, to_py};
use crate::task::{Deliver, PyTask, run_body, start_thread};
use crate::train::to_py_train_as;
use crate::view::{Typed, record_hint};

record_hint!(KitHint, "thought_embeddings.dash", "KitRecord");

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
    other => PyErr::new::<DashError, _>(crate::error::with_causes(&other)),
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

/// The server's options: the address, the reader of the store's workspace the `the` binary hands its dashboard too,
/// and the `the` binary every job runs, found on `PATH`, since this process's own executable is the Python interpreter.
///
/// # Errors
///
/// `ValueError` when `bind` is not an IP address.
fn options(bind: &str, port: u16, control: bool) -> PyResult<DashOptions> {
  let bind: IpAddr = bind.parse().map_err(|_| {
    PyValueError::new_err(format!(
      "bind={} is not an IP address; give one such as '127.0.0.1' (this machine only) or '0.0.0.0' (every network)",
      crate::convert::quoted(bind)
    ))
  })?;

  Ok(DashOptions {
    bind,
    port,
    control,
    exe: Some(PathBuf::from("the")),
    workspace: Some(std::sync::Arc::new(the::workspace::Host)),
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

// A dashboard nobody stopped is released wherever its last reference goes: on an event loop's thread when an awaited
// serve was given up, or on the completer. Stopping it there would hold that thread, and the interpreter, while the
// server winds down, so a plain thread stops it instead.
impl Drop for PyDashboard {
  fn drop(&mut self) {
    let Some(server) = self
      .server
      .get_mut()
      .unwrap_or_else(std::sync::PoisonError::into_inner)
      .take()
    else {
      return;
    };

    // Shared with the thread, so a thread that cannot start leaves the server here to stop.
    let slot = std::sync::Arc::new(Mutex::new(Some(server)));
    let theirs = std::sync::Arc::clone(&slot);

    let started = std::thread::Builder::new()
      .name("the-dash-stop".to_owned())
      .spawn(move || {
        if let Some(server) = theirs.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
          stop_unstopped(server);
        }
      });

    if started.is_ok() {
      return;
    }

    let Some(server) = slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() else {
      return;
    };

    // No thread to stop it on: it stops here, with the interpreter released while it winds down.
    let mut server = Some(server);

    let _ = Python::try_attach(|py| {
      if let Some(server) = server.take() {
        py.detach(move || stop_unstopped(server));
      }
    });

    drop(server);
  }
}

/// Stops a dashboard released while it served, saying so at DEBUG on the thread that stops it.
fn stop_unstopped(server: Dashboard) {
  tracing::debug!(target: "the_py::dash", "stopping a dashboard released while it served");

  drop(server.stop());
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

  /// Stops its jobs, then the server; a second call does nothing.
  ///
  /// No job starts from now on. Each training job is asked to stop through its run's own control (it saves a state),
  /// every other job is sent SIGTERM, and whatever still runs after the grace (30 s) is killed. Then the server stops
  /// accepting, ends every event stream and waits for its threads.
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
/// Off loopback every request needs the token the URL carries, and control is refused. Every job, a resume of a
/// stopped run included, runs the `the` binary found on `PATH`.
///
/// Args:
///     store: The store, read only except for the requests sent to runs.
///     bind: The address to bind.
///     port: The port; 0 for a free one.
///     control: Whether control is served: a run's pause, resume, stop and seal, and jobs started from the page
///         (training, checks, store pushes, downloads).
///     cancel: Stops the start when fired; Ctrl-C fires only the call's own child of it. A dashboard already
///         running is stopped with its `stop()`.
///
/// Returns:
///     The running dashboard.
///
/// Raises:
///     ValueError: `bind` is not an IP address.
///     DashError: The address cannot be bound, or a server thread cannot start.
///     StoreError: The store failed, or `cancel` fired before the server ran.
///     KeyboardInterrupt: The start was interrupted; nothing is served.
///
/// Example:
///     >>> served = _native.dash.serve(store, port=0)
///     >>> served.stop()
#[pyfunction]
#[pyo3(signature = (store, *, bind = "127.0.0.1", port = 7878, control = true, cancel = None))]
pub(crate) fn serve(
  py: Python<'_>,
  store: &PyStore,
  bind: &str,
  port: u16,
  control: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyDashboard> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (serving(store, bind, port, control)?, cancel.clone());

  run_cancellable(py, "dash-serve", &cancel, std::convert::identity, move || body(&watch))
}

/// Starts `serve` and returns its `Task` at once: the host is described and the server started on a Task thread.
///
/// It takes `serve`'s arguments and its result is `serve`'s, from the running loop.
///
/// Args:
///     store: The store, read only except for the requests sent to runs.
///     bind: The address to bind.
///     port: The port; 0 for a free one.
///     control: Whether control is served: a run's pause, resume, stop and seal, and jobs started from the page
///         (training, checks, store pushes, downloads).
///     cancel: Stops the start when fired. A dashboard already running is stopped with its `stop()`.
///
/// Returns:
///     The Task, whose result is the running `Dashboard`.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
///     ValueError: `bind` is not an IP address.
#[pyfunction]
#[pyo3(signature = (store, *, bind = "127.0.0.1", port = 7878, control = true, cancel = None))]
pub(crate) fn start_serve(
  py: Python<'_>,
  store: &PyStore,
  bind: &str,
  port: u16,
  control: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = serving(store, bind, port, control)?;

  start_thread(py, "dash-serve", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let served = body(cancel)?;

    Ok(Box::new(move |py| Ok(Py::new(py, served)?.into_any())))
  })
}

/// The body of `serve` and `start_serve`, the address checked on the calling thread.
///
/// # Errors
///
/// `ValueError` when `bind` is not an IP address.
fn serving(
  store: &PyStore,
  bind: &str,
  port: u16,
  control: bool,
) -> PyResult<impl FnOnce(&Cancel) -> PyResult<PyDashboard> + Send + 'static> {
  let options = options(bind, port, control)?;
  let store = store.inner.clone();

  // Describing the host resolves the compute settings and probes the devices, which can take seconds on a GPU.
  Ok(move |watch: &Cancel| {
    let host = host(&store, watch)?;

    // The library's `serve` takes no `Cancel`: a cancel that fired by now stops here, before anything binds.
    watch.check().map_err(to_py)?;

    let server = the::dash::serve(&store, host, &options).map_err(to_py_dash)?;

    Ok(PyDashboard {
      url: server.url().to_owned(),
      server: Mutex::new(Some(server)),
    })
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
///     cancel: Stops the snapshot when fired; Ctrl-C fires only the call's own child of it.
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
#[pyo3(signature = (store, path, *, plan = None, runs: "typing.Sequence[str] | None" = None, cancel = None))]
pub(crate) fn snapshot(
  py: Python<'_>,
  store: &PyStore,
  path: PathBuf,
  plan: Option<String>,
  runs: Option<Vec<String>>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PathBuf> {
  let body = snapshotting(store, path, plan, runs)?;

  run_body(py, "dash-snapshot", &job_cancel(cancel.map(Bound::get)), body)?.extract(py)
}

/// Starts `snapshot` and returns its `Task` at once: the snapshot is collected and written on a Task thread.
///
/// It takes `snapshot`'s arguments and its result is `snapshot`'s, from the running loop. Fire `cancel` to stop it.
///
/// Args:
///     store: The store.
///     path: The HTML file to write.
///     plan: Every run of this plan, named by its pin or a prefix of its key.
///     runs: These runs, each named by key, unique prefix or name; none when None.
///     cancel: Stops the snapshot when fired; nothing is kept.
///
/// Returns:
///     The Task, whose result is the file written.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
///     ValueError: Neither a plan nor a run is named, or both are.
#[pyfunction]
#[pyo3(signature = (store, path, *, plan = None, runs: "typing.Sequence[str] | None" = None, cancel = None))]
pub(crate) fn start_snapshot(
  py: Python<'_>,
  store: &PyStore,
  path: PathBuf,
  plan: Option<String>,
  runs: Option<Vec<String>>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = snapshotting(store, path, plan, runs)?;

  start_thread(py, "dash-snapshot", job_cancel(cancel.map(Bound::get)), body)
}

/// The body of `snapshot` and `start_snapshot`, the selection checked on the calling thread.
///
/// # Errors
///
/// `ValueError` when neither a plan nor a run is named, or both are.
fn snapshotting(
  store: &PyStore,
  path: PathBuf,
  plan: Option<String>,
  runs: Option<Vec<String>>,
) -> PyResult<impl FnOnce(&Cancel) -> PyResult<Deliver> + Send + 'static> {
  let runs = runs.unwrap_or_default();
  let selection = match (plan, runs.is_empty()) {
    (Some(plan), true) => Selection::Plan(plan),
    (None, false) => Selection::Runs(runs),
    (Some(_), false) => return Err(PyValueError::new_err("name a plan or runs, not both")),
    (None, true) => return Err(PyValueError::new_err("name a plan, or at least one run")),
  };

  let store = store.inner.clone();
  let options = options("127.0.0.1", 0, false)?;

  Ok(move |watch: &Cancel| -> PyResult<Deliver> {
    let host = host(&store, watch)?;

    the::dash::snapshot(&store, host, &options, &selection, &path, watch).map_err(to_py_dash)?;

    Ok(Box::new(move |py| Ok(path.into_pyobject(py)?.into_any().unbind())))
  })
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
pub(crate) fn kit(py: Python<'_>) -> PyResult<Typed<'_, KitHint>> {
  let modules = PyDict::new(py);

  for (name, source) in html::modules() {
    modules.set_item(name, source)?;
  }

  let found = PyDict::new(py);
  found.set_item("modules", modules)?;
  found.set_item("css", html::stylesheet())?;

  Ok(Typed::new(found.into_any()))
}
