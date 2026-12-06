//! `thought_embeddings.models`: the model registry and the Hub files of each model, as store artifacts.
//!
//! The registry is found as the command line finds it: the workspace that encloses the working directory, then the
//! one this package was built in. Records cross as plain dicts that the Python package turns into dataclasses.

mod gate;
mod pinning;
mod states;

use std::path::PathBuf;

use pyo3::prelude::*;
use the::hub::{HubError as Error, HubOptions, ModelEntry, ModelState, Registry};
use the::store::io::Lane;
use the::store::{Cancel, Store, StoreError as CoreStoreError};

use crate::aio::to_py_io;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::convert::plain;
use crate::error::native_error;
use crate::store::{PyStore, to_py};
use crate::task::{PyTask, start_async, start_thread};
use crate::view::{Typed, record_hint};

record_hint!(EntryHint, EntriesHint, "thought_embeddings.models", "ModelEntryRecord");
record_hint!(StateHint, StatesHint, "thought_embeddings.models", "ModelStateRecord");
record_hint!(ParityHint, "thought_embeddings.models", "ParityRecord");

native_error! {
  /// An error raised by the model registry or a model's Hub files.
  ///
  /// Raised for an unknown model, a file the store lacks, a size or checksum that differs from the registry's, or a
  /// licence that is not accepted.
  ///
  /// Store failures raise `StoreError` instead; a parity gate raises `TextError`.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     models.entry('no-such-model')
  ///     ... except thought_embeddings.models.ModelError as error:
  ///     ...     print('no-such-model' in str(error))
  ///     True
  ModelError in "thought_embeddings.models";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(ModelError('not fetched'))
  ///     'not fetched'
  new;

  /// The registry's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps a registry or Hub error to its Python exception: store failures and cancellations keep their own classes.
pub(crate) fn to_py_model(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    Error::Cancelled => to_py(CoreStoreError::Cancelled),
    other => PyErr::new::<ModelError, _>(crate::error::with_causes(&other)),
  }
}

/// The registry of the workspace that encloses the working directory, or else the one this package was built in.
///
/// # Errors
///
/// `ModelError` if no workspace is found or `models/registry.toml` does not read.
pub(crate) fn find_registry() -> PyResult<Registry> {
  crate::anchor_workspace();

  Registry::find().map_err(to_py_model)
}

/// The entry called `name`, cloned out of the registry.
///
/// # Errors
///
/// `ModelError` naming the registry's models if `name` is not one, and the errors of [`find_registry`].
pub(crate) fn find_entry(name: &str) -> PyResult<ModelEntry> {
  find_registry()?.get(name).cloned().map_err(to_py_model)
}

/// Lists every model of the registry.
///
/// Returns:
///     One record per model: `name`, `status`, `role`, `source` (endpoint, repo, revision and files with sizes and
///     SHA-256), `spec` (what a loader builds) and `card` (licence, gate, languages).
///
/// Raises:
///     ModelError: No workspace encloses the working directory, or the registry does not read.
///
/// Example:
///     >>> [entry['name'] for entry in _native.models.registry()][0]
///     'tiny-bert'
#[pyfunction]
pub(crate) fn registry(py: Python<'_>) -> PyResult<Typed<'_, EntriesHint>> {
  let registry = py.detach(find_registry)?;

  Ok(Typed::new(plain(py, &registry.entries())?))
}

/// One model of the registry.
///
/// Args:
///     name: The model's name, as a recipe writes it.
///
/// Returns:
///     The model's record, as `registry` lists it.
///
/// Raises:
///     ModelError: The registry has no model of that name (the message lists the names).
///
/// Example:
///     >>> _native.models.entry('tiny-bert')['status']
///     'candidate'
#[pyfunction]
pub(crate) fn entry<'py>(py: Python<'py>, name: &str) -> PyResult<Typed<'py, EntryHint>> {
  let name = name.to_owned();
  let entry = py.detach(move || find_entry(&name))?;

  Ok(Typed::new(plain(py, &entry)?))
}

/// What the store holds of a model's files, with no network.
///
/// Args:
///     store: The store the model's files are artifacts of.
///     name: The model's name.
///
/// Returns:
///     A record: `name` and `files`, each with its `path`, `bytes`, `key` (None while the registry records no
///     checksum) and whether it is `present`.
///
/// Raises:
///     ModelError: The registry has no such model.
///
/// Example:
///     >>> _native.models.status(store, 'tiny-bert')['files'][0]['present']
///     True
#[pyfunction]
pub(crate) fn status<'py>(py: Python<'py>, store: &PyStore, name: &str) -> PyResult<Typed<'py, StateHint>> {
  let (store, name) = (store.inner.clone(), name.to_owned());

  let state = py.detach(move || -> PyResult<ModelState> {
    let entry = find_entry(&name)?;

    the::hub::status(&store, &entry).map_err(to_py_model)
  })?;

  Ok(Typed::new(plain(py, &state)?))
}

/// The Hub's options from the environment, with `token` in place of `THE_HF_TOKEN` when one is given.
pub(crate) fn hub_options(token: Option<String>) -> HubOptions {
  let mut options = HubOptions::from_env();

  if let Some(token) = token {
    options.token = Some(token.into());
  }

  options
}

/// The registry's entries for `names`, in order, cloned.
///
/// # Errors
///
/// The errors of finding the registry, and an unknown name's.
fn entries(names: &[String]) -> Result<Vec<ModelEntry>, Error> {
  let registry = Registry::find()?;

  names.iter().map(|name| registry.get(name).cloned()).collect()
}

/// Downloads the files of some models that the store lacks: the one command that uses the network.
///
/// Downloads resume a partial file and are checked against the registry's size and checksum as the bytes arrive; each
/// file becomes an artifact. The call runs on a worker thread, so other Python threads keep running, and Ctrl-C stops
/// it with the finished files kept. A rerun resumes after them. The endpoint is `THE_HF_ENDPOINT` when set.
///
/// Args:
///     store: The store the files become artifacts of.
///     names: The models to fetch.
///     token: A Hub access token for a gated model; `THE_HF_TOKEN` when None. It is sent as one header and never
///         logged or stored.
///     cancel: Stops the fetch when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     One record per model, as `status` returns it, after the fetch.
///
/// Raises:
///     ModelError: A model is unknown, unpinned or of a licence that is not accepted, or a file differs from the
///         registry's size or checksum.
///     StoreError: The store failed, or the fetch was stopped.
///     KeyboardInterrupt: The fetch was interrupted.
///
/// Example:
///     >>> _native.models.fetch(store, 'e5-base-v2')[0]['name']
///     'e5-base-v2'
#[pyfunction]
#[pyo3(signature = (store, *names: "str", token = None, cancel = None))]
pub(crate) fn fetch<'py>(
  py: Python<'py>,
  store: &PyStore,
  names: Vec<String>,
  token: Option<String>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Typed<'py, StatesHint>> {
  let store = store.inner.clone();
  let cancel = job_cancel(cancel.map(Bound::get));
  let watch = cancel.clone();

  let states = run_cancellable(
    py,
    "fetch",
    &cancel,
    to_py_model,
    move || -> Result<Vec<ModelState>, Error> {
      let entries = entries(&names)?;

      the::hub::fetch(&store, &entries.iter().collect::<Vec<_>>(), &hub_options(token), &watch)
    },
  )?;

  Ok(Typed::new(plain(py, &states)?))
}

/// Starts `fetch` and returns its `Task` at once: the downloads run on the async runtime, holding no thread.
///
/// It takes `fetch`'s arguments and its result is `fetch`'s, from the running loop. Fire `cancel` to stop it.
///
/// Args:
///     store: The store the files become artifacts of.
///     names: The models to fetch.
///     token: A Hub access token for a gated model; `THE_HF_TOKEN` when None.
///     cancel: Stops the fetch when fired.
///
/// Returns:
///     The Task, whose result is the records `fetch` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, *names: "str", token = None, cancel = None))]
pub(crate) fn start_fetch(
  py: Python<'_>,
  store: &PyStore,
  names: Vec<String>,
  token: Option<String>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let store = store.inner.clone();

  start_async(
    py,
    "fetch",
    job_cancel(cancel.map(Bound::get)),
    move |cancel| async move {
      let entries = the::io::blocking(Lane::Call, &cancel, move |_| entries(&names))
        .await
        .map_err(to_py_io)?
        .map_err(to_py_model)?;

      let found = the::hub::fetch_async(store, entries, hub_options(token), cancel)
        .await
        .map_err(to_py_model)?;

      Ok(crate::task::plain(found))
    },
  )
}

/// The body of `add` and `start_add`: the folder's files checked and published under the call's token.
fn adding(
  store: Store,
  name: String,
  source: PathBuf,
) -> impl FnOnce(&Cancel) -> PyResult<ModelState> + Send + 'static {
  move |cancel: &Cancel| {
    let entry = find_entry(&name)?;

    the::hub::add(&store, &entry, &source, cancel).map_err(to_py_model)
  }
}

/// Imports a model's files from a folder, under the keys a fetch would give them.
///
/// Every file is read once and checked against the registry's size and checksum before anything is published, so a
/// wrong file publishes nothing. The folder's files are copied, never moved.
///
/// Args:
///     store: The store the files become artifacts of.
///     name: The model's name.
///     source: The folder that holds the files, at the paths the registry lists.
///     cancel: Stops the import when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The model's record, as `status` returns it, after the import.
///
/// Raises:
///     ModelError: The model is unknown, a file is missing from the folder, or differs from the registry's.
///     StoreError: The store failed, or the import was stopped.
///     KeyboardInterrupt: The import was interrupted.
///
/// Example:
///     >>> _native.models.add(store, 'tiny-bert', 'downloads/tiny-bert')['name']
///     'tiny-bert'
#[pyfunction]
#[pyo3(signature = (store, name, source, *, cancel = None))]
pub(crate) fn add<'py>(
  py: Python<'py>,
  store: &PyStore,
  name: &str,
  source: PathBuf,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Typed<'py, StateHint>> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (adding(store.inner.clone(), name.to_owned(), source), cancel.clone());

  let state = run_cancellable(py, "add-model", &cancel, std::convert::identity, move || body(&watch))?;

  Ok(Typed::new(plain(py, &state)?))
}

/// Starts `add` and returns its `Task` at once: the files are checked and published on a Task thread.
///
/// It takes `add`'s arguments and its result is `add`'s, from the running loop.
///
/// Args:
///     store: The store the files become artifacts of.
///     name: The model's name.
///     source: The folder that holds the files, at the paths the registry lists.
///     cancel: Stops the import when fired.
///
/// Returns:
///     The Task, whose result is the record `add` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, name, source, *, cancel = None))]
pub(crate) fn start_add(
  py: Python<'_>,
  store: &PyStore,
  name: &str,
  source: PathBuf,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = adding(store.inner.clone(), name.to_owned(), source);

  start_thread(py, "add-model", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let state = body(cancel)?;

    Ok(crate::task::plain(state))
  })
}

/// The body of `verify` and `start_verify`: the stored files hashed again under the call's token.
fn verifying(store: Store, name: String) -> impl FnOnce(&Cancel) -> PyResult<ModelState> + Send + 'static {
  move |cancel: &Cancel| {
    let entry = find_entry(&name)?;

    the::hub::verify(&store, &entry, cancel).map_err(to_py_model)
  }
}

/// Hashes a model's stored files again and compares them with the registry.
///
/// Args:
///     store: The store the files are artifacts of.
///     name: The model's name.
///     cancel: Stops the check when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The model's record, as `status` returns it, after the check.
///
/// Raises:
///     ModelError: The model is unknown, or a stored file differs from the registry's size or checksum.
///     StoreError: The check was stopped.
///     KeyboardInterrupt: The check was interrupted.
///
/// Example:
///     >>> _native.models.verify(store, 'tiny-bert')['files'][0]['present']
///     True
#[pyfunction]
#[pyo3(signature = (store, name, *, cancel = None))]
pub(crate) fn verify<'py>(
  py: Python<'py>,
  store: &PyStore,
  name: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Typed<'py, StateHint>> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (verifying(store.inner.clone(), name.to_owned()), cancel.clone());

  let state = run_cancellable(py, "verify-model", &cancel, std::convert::identity, move || {
    body(&watch)
  })?;

  Ok(Typed::new(plain(py, &state)?))
}

/// Starts `verify` and returns its `Task` at once: the files are hashed on a Task thread.
///
/// It takes `verify`'s arguments and its result is `verify`'s, from the running loop.
///
/// Args:
///     store: The store the files are artifacts of.
///     name: The model's name.
///     cancel: Stops the check when fired.
///
/// Returns:
///     The Task, whose result is the record `verify` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, name, *, cancel = None))]
pub(crate) fn start_verify(
  py: Python<'_>,
  store: &PyStore,
  name: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = verifying(store.inner.clone(), name.to_owned());

  start_thread(py, "verify-model", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let state = body(cancel)?;

    Ok(crate::task::plain(state))
  })
}

pub(crate) use gate::{parity, start_parity};
pub(crate) use pinning::{pin, start_pin};
pub(crate) use states::status_many;
