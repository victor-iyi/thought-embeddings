//! `thought_embeddings.models`: the model registry and the Hub files of each model, as store artifacts.
//!
//! The registry is found as the command line finds it: the workspace that encloses the working directory, then the
//! one this package was built in. Records cross as plain dicts that the Python package turns into dataclasses.

mod pinning;

use std::path::PathBuf;

use pyo3::prelude::*;
use the::hub::{HubError as Error, HubOptions, ModelEntry, ModelState, Registry};
use the::store::{Cancel, Store, StoreError as CoreStoreError};

use crate::cancel::run_cancellable;
use crate::compute::process_settings;
use crate::convert::plain;
use crate::error::native_error;
use crate::store::{PyStore, to_py};
use crate::text::to_py_text;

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
    other => PyErr::new::<ModelError, _>(other.to_string()),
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
#[pyo3(signature = () -> "list[dict[str, object]]")]
pub(crate) fn registry(py: Python<'_>) -> PyResult<Py<PyAny>> {
  let registry = py.detach(find_registry)?;

  Ok(plain(py, &registry.entries())?.unbind())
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
#[pyo3(signature = (name) -> "dict[str, object]")]
pub(crate) fn entry(py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
  let name = name.to_owned();
  let entry = py.detach(move || find_entry(&name))?;

  Ok(plain(py, &entry)?.unbind())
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
#[pyo3(signature = (store, name) -> "dict[str, object]")]
pub(crate) fn status(py: Python<'_>, store: &PyStore, name: &str) -> PyResult<Py<PyAny>> {
  let (store, name) = (store.inner.clone(), name.to_owned());

  let state = py.detach(move || -> PyResult<ModelState> {
    let entry = find_entry(&name)?;

    the::hub::status(&store, &entry).map_err(to_py_model)
  })?;

  Ok(plain(py, &state)?.unbind())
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
///
/// Returns:
///     One record per model, as `status` returns it, after the fetch.
///
/// Raises:
///     ModelError: A model is unknown, unpinned or of a licence that is not accepted, or a file differs from the
///         registry's size or checksum.
///     StoreError: The store failed.
///     KeyboardInterrupt: The fetch was interrupted.
///
/// Example:
///     >>> _native.models.fetch(store, 'e5-base-v2')[0]['name']
///     'e5-base-v2'
#[pyfunction]
#[pyo3(signature = (store, *names: "str", token = None) -> "list[dict[str, object]]")]
pub(crate) fn fetch(py: Python<'_>, store: &PyStore, names: Vec<String>, token: Option<String>) -> PyResult<Py<PyAny>> {
  let store = store.inner.clone();
  let cancel = Cancel::new();
  let watch = cancel.clone();

  let states = run_cancellable(
    py,
    "fetch",
    &cancel,
    to_py_model,
    move || -> Result<Vec<ModelState>, Error> {
      let registry = Registry::find()?;
      let entries = names
        .iter()
        .map(|name| registry.get(name))
        .collect::<Result<Vec<&ModelEntry>, Error>>()?;

      let mut options = HubOptions::from_env();

      if token.is_some() {
        options.token = token;
      }

      the::hub::fetch(&store, &entries, &options, &watch)
    },
  )?;

  Ok(plain(py, &states)?.unbind())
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
///
/// Returns:
///     The model's record, as `status` returns it, after the import.
///
/// Raises:
///     ModelError: The model is unknown, a file is missing from the folder, or differs from the registry's.
///     StoreError: The store failed.
///
/// Example:
///     >>> _native.models.add(store, 'tiny-bert', 'downloads/tiny-bert')['name']
///     'tiny-bert'
#[pyfunction]
#[pyo3(signature = (store, name, source) -> "dict[str, object]")]
pub(crate) fn add(py: Python<'_>, store: &PyStore, name: &str, source: PathBuf) -> PyResult<Py<PyAny>> {
  let (store, name) = (store.inner.clone(), name.to_owned());

  let state = py.detach(move || -> PyResult<ModelState> {
    let entry = find_entry(&name)?;

    the::hub::add(&store, &entry, &source).map_err(to_py_model)
  })?;

  Ok(plain(py, &state)?.unbind())
}

/// Hashes a model's stored files again and compares them with the registry.
///
/// Args:
///     store: The store the files are artifacts of.
///     name: The model's name.
///
/// Returns:
///     The model's record, as `status` returns it, after the check.
///
/// Raises:
///     ModelError: The model is unknown, or a stored file differs from the registry's size or checksum.
///     KeyboardInterrupt: The check was interrupted.
///
/// Example:
///     >>> _native.models.verify(store, 'tiny-bert')['files'][0]['present']
///     True
#[pyfunction]
#[pyo3(signature = (store, name) -> "dict[str, object]")]
pub(crate) fn verify(py: Python<'_>, store: &PyStore, name: &str) -> PyResult<Py<PyAny>> {
  let (store, name) = (store.inner.clone(), name.to_owned());
  let cancel = Cancel::new();
  let watch = cancel.clone();

  let state = run_cancellable(py, "verify-model", &cancel, std::convert::identity, move || {
    let entry = find_entry(&name)?;

    the::hub::verify(&store, &entry, &watch).map_err(to_py_model)
  })?;

  Ok(plain(py, &state)?.unbind())
}

/// Runs a BERT-family encoder against reference outputs and publishes the record, or finds it.
///
/// The gate checks every stored file, the token ids and the hidden states and pooled vectors in `f64` and `f32` against
/// the reference. A gate that fails is recorded too: `failures` says why.
///
/// Args:
///     store: The store the model's files and the record live in.
///     name: The model's name.
///     reference: The reference file (`.npz`) made by the reference implementation.
///
/// Returns:
///     A record: the gate's `report` with every difference it measured, `passed`, the record's `key` and `outcome`.
///
/// Raises:
///     TextError: A file is not in the store, the reference is malformed or names another revision, or the entry is
///         not a BERT-family encoder.
///     KeyboardInterrupt: The gate was interrupted.
///
/// Example:
///     >>> _native.models.parity(store, 'tiny-bert', 'reference.npz')['passed']
///     True
#[pyfunction]
#[pyo3(signature = (store, name, reference) -> "dict[str, object]")]
pub(crate) fn parity(py: Python<'_>, store: &PyStore, name: &str, reference: PathBuf) -> PyResult<Py<PyAny>> {
  let (store, name): (Store, String) = (store.inner.clone(), name.to_owned());
  let cancel = Cancel::new();
  let watch = cancel.clone();

  let stored = run_cancellable(
    py,
    "parity",
    &cancel,
    to_py_text,
    move || -> Result<_, the::text::TextError> {
      let registry = Registry::find()?;
      let entry = registry.get(&name)?;
      let settings = process_settings(Some(&store))?;
      let compute = the::compute::Compute::resolve(Some("flex"), &settings)?;

      the::text::parity(&store, entry, &reference, &compute, &watch)
    },
  )?;

  let record = serde_json::json!({
    "key": stored.artifact.key().to_hex(),
    "outcome": stored.outcome,
    "passed": stored.report.passed(),
    "report": stored.report,
  });

  Ok(crate::convert::to_python(py, &record)?.unbind())
}

pub(crate) use pinning::pin;
