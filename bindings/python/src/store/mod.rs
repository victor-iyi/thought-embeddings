//! `thought_embeddings.store`: the content-addressed store, as the Python classes [`PyStore`] (`Store`),
//! [`PyArtifact`] (`Artifact`), [`StoreStatus`] and [`StoreError`].
//!
//! Every method wraps one call on [`the::store::Store`] and releases the interpreter while it touches
//! the disk. Keys cross the boundary as 64 hex characters and outcomes as the lower-case names the store serialises
//! (`'created'`, `'hit'`, ...), so Python never sees a Rust type it cannot print.

mod artifact;
mod error;
mod put;
mod status;

use std::convert::Infallible;
use std::ffi::CString;
use std::path::{Path, PathBuf};

use pyo3::exceptions::PyUserWarning;
use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyBytes, PyString};
use the::store::{Cancel, DirTier, Key, Outcome, Store, Verification};

pub(crate) use artifact::{PyArtifact, artifact_dirs};
pub(crate) use error::{StoreError, to_py};
pub(crate) use status::StoreStatus;

use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::choice::Choice;
use crate::task::{PyTask, start_thread};

/// One row of `Store.verify_many`: the key, how it passed (`hashed` or `stamped`), or why it did not.
type VerifiedRow = (PyKey, Option<Choice<Verification>>, Option<String>);

/// The body of `verify_many` and `start_verify_many`: each key verified, one row each, in the order asked.
fn verifying(store: Store, keys: Vec<Key>, force: bool) -> impl FnOnce(&Cancel) -> Vec<VerifiedRow> + Send + 'static {
  move |cancel: &Cancel| {
    store
      .verify_many(&keys, force, cancel)
      .into_iter()
      .map(|(key, row)| match row {
        Ok(how) => (PyKey(key), Some(Choice(how)), None),
        Err(error) => (PyKey(key), None, Some(error.to_string())),
      })
      .collect()
  }
}

/// The type hint of a key: the alias `Key` the store module declares.
const KEY_HINT: PyStaticExpr = PyStaticExpr::Attribute {
  value: &PyStaticExpr::Name {
    id: crate::choice::module_path!(store),
  },
  attr: "Key",
};

/// The alias `Key` the store module declares: `str` at run time and in the stubs, named so a signature says what it
/// takes.
pub(crate) struct KeyAlias;

impl<'py> IntoPyObject<'py> for KeyAlias {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = PyErr;

  const OUTPUT_TYPE: PyStaticExpr = PyStaticExpr::Subscript {
    value: &crate::choice::TYPE_ALIAS,
    slice: &PyStaticExpr::Name { id: "str" },
  };

  fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
    let alias = py.import("typing")?.getattr("TypeAliasType")?;

    alias.call1(("Key", py.get_type::<PyString>()))
  }
}

/// An artifact's key at the Python boundary: read from 64 lowercase hex characters, written as them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PyKey(pub Key);

impl<'a, 'py> FromPyObject<'a, 'py> for PyKey {
  type Error = PyErr;

  const INPUT_TYPE: PyStaticExpr = KEY_HINT;

  fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
    let text: PyBackedStr = obj.extract()?;

    text.parse().map(Self).map_err(to_py)
  }
}

impl<'py> IntoPyObject<'py> for PyKey {
  type Target = PyString;
  type Output = Bound<'py, PyString>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = KEY_HINT;

  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(PyString::new(py, &self.0.to_hex()))
  }
}

/// The content-addressed store: every expensive result is an artifact, produced once and found by its key.
///
/// Calls that touch the disk release the interpreter, so other Python threads keep running.
///
/// Example:
///     >>> import tempfile
///     >>> store = Store(tempfile.mkdtemp())
///     >>> key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')
///     >>> outcome
///     'created'
#[pyclass(name = "Store", module = "thought_embeddings.store", frozen)]
pub(crate) struct PyStore {
  /// The Rust store: a root path and a shared remote handle, cheap to clone, so worker threads take their own.
  pub(crate) inner: Store,
}

/// Why `root` is a surprising place for a store, if it is: inside a workspace but outside its `res/` folder.
///
/// Everything the system writes belongs under the workspace's `res/`; a store opened beside the code (a relative
/// `res/store` typed from a sub-folder, say) fills up unseen. A store outside any workspace is the caller's choice.
///
/// `root` need not exist yet. A relative root is read against the working directory, as opening it will.
///
/// Returns the warning's text, or `None` when the root is under `res/`, outside every workspace, or cannot be made
/// absolute or written as a C string.
fn outside_res(root: &Path) -> Option<CString> {
  let root = std::path::absolute(root).ok()?;
  let workspace = the::store::find_workspace(&root)?;
  let res = workspace.join(the::store::RES_DIR);

  if root.starts_with(&res) {
    return None;
  }

  CString::new(format!(
    "the store {} is inside the workspace {} but outside {}: a store there is easy to lose track of",
    root.display(),
    workspace.display(),
    res.display(),
  ))
  .ok()
}

#[pymethods]
impl PyStore {
  /// Opens a store, creating it if needed.
  ///
  /// Args:
  ///     root: The store directory. Without one it opens the store `the` would: `$THE_STORE` (absolute), else
  ///         `res/store` in the workspace enclosing the working directory or this package; elsewhere one is required.
  ///     remote: An existing directory used as the remote tier (a mount, say): artifacts missing locally are fetched
  ///         from it, never redone.
  ///
  /// Raises:
  ///     StoreError: The directory cannot be created, `$THE_STORE` is relative, or `remote` is not a directory.
  ///
  /// Warns:
  ///     UserWarning: `root` is inside a thought-embeddings workspace but outside its `res/` folder, where a store
  ///         is easy to lose track of.
  ///
  /// Example:
  ///     >>> store = Store(tempfile.mkdtemp(), remote='/mnt/shared/the-store')
  #[new]
  #[pyo3(signature = (root = None, remote = None))]
  fn new(py: Python<'_>, root: Option<PathBuf>, remote: Option<PathBuf>) -> PyResult<Self> {
    let explicit = root.is_some();
    let root = crate::or_default(root, the::store::default_root).map_err(to_py)?;

    // Opening creates folders, on the remote tier too, and a mounted remote can be slow: other threads keep running.
    let (inner, stray) = py
      .detach(|| {
        let stray = if explicit { outside_res(&root) } else { None };
        let store = Store::open(root)?;

        let store = match remote {
          Some(remote) => store.with_remote(DirTier::open(remote)?),
          None => store,
        };

        Ok::<_, the::store::StoreError>((store, stray))
      })
      .map_err(to_py)?;

    if let Some(message) = stray {
      PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, 1)?;
    }

    Ok(Self { inner })
  }

  /// The store's root directory.
  #[getter]
  fn root(&self) -> PathBuf {
    self.inner.root().to_path_buf()
  }

  /// Counts the store's contents.
  ///
  /// Returns:
  ///     Artifacts, bytes, pins, stale staging, quarantine and the remote tier.
  ///
  /// Raises:
  ///     StoreError: The store cannot be read.
  ///
  /// Example:
  ///     >>> store.status().artifacts
  ///     0
  fn status(&self, py: Python<'_>) -> PyResult<StoreStatus> {
    let status = py.detach(|| self.inner.status()).map_err(to_py)?;

    Ok(status.into())
  }

  /// Lists every published artifact.
  ///
  /// Every artifact's manifest is read to order them by creation time, so the call costs one small read per
  /// artifact. A manifest that does not parse is an error here; `status()` counts it as `unreadable` instead.
  ///
  /// Returns:
  ///     The artifacts' keys (64 hex characters), oldest first.
  ///
  /// Raises:
  ///     StoreError: The store cannot be read, or an artifact's manifest does not parse.
  ///
  /// Example:
  ///     >>> len(store.keys())
  ///     1
  fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
    let manifests = py.detach(|| self.inner.list()).map_err(to_py)?;

    Ok(manifests.into_iter().map(|m| m.key.to_hex()).collect())
  }

  /// Stores `data` as the single file `name` of an artifact of `kind`, unless the store already holds it.
  ///
  /// The key covers `kind`, the normalised `name` (`a/./b.txt` is `a/b.txt`), the BLAKE3 of `data` and
  /// `params_json`, so the same bytes are stored once and different bytes never collide. `data` is read in place,
  /// never copied, and hashed once.
  ///
  /// Args:
  ///     kind: The artifact kind, such as `'demo.note'`.
  ///     name: The file's path inside the artifact; it may not be absolute, empty, `manifest.json` or climb out.
  ///     data: The file's bytes.
  ///     params_json: Parameters (a JSON document) that are part of the key.
  ///
  /// Returns:
  ///     The key, and how it was obtained: `'created'`, `'hit'` (already held), `'fetched'` (from the remote tier)
  ///     or `'raced'` (another process produced it at the same time).
  ///
  /// Raises:
  ///     StoreError: `name` is refused, `params_json` is not JSON, or writing fails.
  ///
  /// Example:
  ///     >>> store.put_bytes('demo.note', 'note.txt', b'hello', '{"n": 1}')[1]
  ///     'created'
  #[pyo3(signature = (kind, name, data, params_json = "{}"))]
  fn put_bytes(
    &self,
    py: Python<'_>,
    kind: &str,
    name: &str,
    data: &Bound<'_, PyBytes>,
    params_json: &str,
  ) -> PyResult<(PyKey, Choice<Outcome>)> {
    put::put_bytes(py, &self.inner, kind, name, data, params_json)
  }

  /// Stores several files in one call, each as `put_bytes` would, hashed together on all cores.
  ///
  /// `bytes` items are read in place; any other C-contiguous buffer (`bytearray`, `memoryview`, a NumPy array) is
  /// copied once first, since a writable buffer could change under the hash. Every name and parameter set is checked
  /// before anything is published, so a bad item publishes nothing. The files are then published one after another,
  /// in the order given; a key that repeats is published once and its later rows say `'hit'`.
  ///
  /// Args:
  ///     items: `(kind, name, data)` or `(kind, name, data, params_json)` per file, `params_json` being `'{}'` when
  ///         left out; `data` is any C-contiguous buffer.
  ///     cancel: Stops the call when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     One `(key, outcome)` per item, in order, as `put_bytes` returns them.
  ///
  /// Raises:
  ///     StoreError: A name is refused, parameters are not JSON, writing fails, or the call was stopped.
  ///     TypeError: An item is not of the forms above, or its data is not a C-contiguous buffer.
  ///     KeyboardInterrupt: The call was interrupted.
  ///
  /// Example:
  ///     >>> store.put_many([('demo.note', 'a.txt', b'one'), ('demo.note', 'b.txt', bytearray(b'two'))])[0][1]
  ///     'created'
  #[pyo3(signature = (
    items: "typing.Iterable[tuple[str, str, typing.Any] | tuple[str, str, typing.Any, str]]",
    *,
    cancel = None,
  ))]
  fn put_many(
    &self,
    py: Python<'_>,
    items: &Bound<'_, PyAny>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<Vec<(PyKey, Choice<Outcome>)>> {
    put::put_many(py, &self.inner, items, cancel)
  }

  /// Starts `put_many` and returns its `Task` at once: the files are hashed and published on a Task thread.
  ///
  /// The items are checked and read before it returns. It takes `put_many`'s arguments and its result is
  /// `put_many`'s, from the running loop.
  ///
  /// Args:
  ///     items: `(kind, name, data)` or `(kind, name, data, params_json)` per file.
  ///     cancel: Stops the call when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the rows `put_many` returns.
  ///
  /// Raises:
  ///     StoreError: A name is refused or parameters are not JSON.
  ///     TypeError: An item is not of the forms `put_many` takes.
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (items, *, cancel = None))]
  fn start_put_many(
    &self,
    py: Python<'_>,
    items: &Bound<'_, PyAny>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    put::start_put_many(py, &self.inner, items, cancel)
  }

  /// Finds an artifact and verifies it, once: every file of it is then read through the returned object.
  ///
  /// Args:
  ///     key: The artifact's key.
  ///
  /// Returns:
  ///     The artifact, or `None` if the store does not hold it. An artifact that fails verification is quarantined
  ///     and reported absent (`None`), so producing it again rebuilds it.
  ///
  /// Raises:
  ///     StoreError: `key` is not a key, or the store cannot be read.
  ///
  /// Example:
  ///     >>> artifact = store.artifact(key)
  ///     >>> artifact.kind, artifact.files
  ///     ('demo.note', ['note.txt'])
  fn artifact(&self, py: Python<'_>, key: PyKey) -> PyResult<Option<PyArtifact>> {
    let PyKey(key) = key;
    let artifact = py.detach(|| self.inner.get(&key)).map_err(to_py)?;

    Ok(artifact.map(PyArtifact::from))
  }

  /// Finds one file of a verified artifact.
  ///
  /// The artifact is verified on every call; to read several of its files, take `artifact(key)` once.
  ///
  /// Args:
  ///     key: The artifact's key.
  ///     name: The file's path inside the artifact.
  ///
  /// Returns:
  ///     The file's absolute path, or `None` if the store does not hold the artifact. An artifact that fails
  ///     verification is quarantined and reported absent (`None`), so producing it again rebuilds it.
  ///
  /// Raises:
  ///     StoreError: `key` is not a key, `name` leaves the artifact, or the store cannot be read.
  ///
  /// Example:
  ///     >>> store.path(key, 'note.txt').read_bytes()
  ///     b'hello'
  fn path(&self, py: Python<'_>, key: PyKey, name: &str) -> PyResult<Option<PathBuf>> {
    let PyKey(key) = key;
    let artifact = py.detach(|| self.inner.get(&key)).map_err(to_py)?;

    artifact.map(|a| a.path(name)).transpose().map_err(to_py)
  }

  /// Verifies an artifact's files against its manifest.
  ///
  /// Args:
  ///     key: The artifact's key.
  ///     force: Hash every file even when its size and change time are unchanged since the last check.
  ///
  /// Returns:
  ///     `'hashed'` if the files were read and hashed, `'stamped'` if their recorded stamps vouched for them.
  ///
  /// Raises:
  ///     StoreError: `key` is not a key, the store does not hold it, or a file does not match (the artifact is then
  ///         quarantined).
  ///
  /// Example:
  ///     >>> store.verify(key), store.verify(key, force=True)
  ///     ('stamped', 'hashed')
  #[pyo3(signature = (key, force = false))]
  fn verify(&self, py: Python<'_>, key: PyKey, force: bool) -> PyResult<Choice<Verification>> {
    let PyKey(key) = key;

    py.detach(|| self.inner.verify(&key, force)).map(Choice).map_err(to_py)
  }

  /// Verifies many artifacts, several at a time, and carries on past a failure.
  ///
  /// One corrupt artifact never hides the state of the rest: each key gets its own answer, in the order asked.
  /// Name each key once. The check runs on a worker thread, so Ctrl-C stops it before the next artifact.
  ///
  /// Args:
  ///     keys: The artifacts' keys.
  ///     force: Hash every file even when its size and change time are unchanged since the last check.
  ///     cancel: Stops the check when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     One `(key, how, error)` per key, in the order of `keys`. For an artifact that passed, `how` is `'hashed'`
  ///     or `'stamped'` and `error` is `None`. For one that did not, `how` is `None` and `error` says why: the
  ///     store does not hold it, or a file does not match (the artifact is then quarantined).
  ///
  /// Raises:
  ///     StoreError: One of `keys` is not a key; nothing is verified then.
  ///     KeyboardInterrupt: The check was interrupted and cancelled.
  ///
  /// Example:
  ///     >>> store.verify_many([key], force=True)
  ///     [('5c1f...', 'hashed', None)]
  #[pyo3(signature = (keys: "typing.Sequence[Key]", force = false, *, cancel = None))]
  fn verify_many(
    &self,
    py: Python<'_>,
    keys: Vec<PyKey>,
    force: bool,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<Vec<VerifiedRow>> {
    let keys: Vec<Key> = keys.into_iter().map(|PyKey(key)| key).collect();
    let cancel = job_cancel(cancel.map(Bound::get));
    let (body, stop) = (verifying(self.inner.clone(), keys, force), cancel.clone());

    // The job itself cannot fail: each artifact's failure is a row of its answer.
    run_cancellable(
      py,
      "verify",
      &cancel,
      |never: Infallible| match never {},
      move || Ok(body(&stop)),
    )
  }

  /// Starts `verify_many` and returns its `Task` at once: the artifacts are verified on a Task thread.
  ///
  /// It takes `verify_many`'s arguments and its result is `verify_many`'s, from the running loop.
  ///
  /// Args:
  ///     keys: The artifacts' keys.
  ///     force: Hash every file even when its size and change time are unchanged.
  ///     cancel: Stops the check when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the rows `verify_many` returns.
  ///
  /// Raises:
  ///     StoreError: One of `keys` is not a key.
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (keys: "typing.Sequence[Key]", force = false, *, cancel = None))]
  fn start_verify_many(
    &self,
    py: Python<'_>,
    keys: Vec<PyKey>,
    force: bool,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let keys: Vec<Key> = keys.into_iter().map(|PyKey(key)| key).collect();
    let body = verifying(self.inner.clone(), keys, force);

    start_thread(py, "verify", job_cancel(cancel.map(Bound::get)), move |cancel| {
      let rows = body(cancel);

      Ok(Box::new(move |py| Ok(rows.into_pyobject(py)?.into_any().unbind())))
    })
  }

  /// Pins an artifact so garbage collection keeps it and its inputs.
  ///
  /// Args:
  ///     name: The pin's name (letters, digits, `-`, `_` and `.`); an existing pin of that name moves.
  ///     key: The artifact's key.
  ///
  /// Raises:
  ///     StoreError: The name is refused, or the store does not hold the artifact.
  ///
  /// Example:
  ///     >>> store.pin('kept', key)
  fn pin(&self, py: Python<'_>, name: &str, key: PyKey) -> PyResult<()> {
    let PyKey(key) = key;

    py.detach(|| {
      if !self.inner.contains(&key) {
        return Err(to_py(format!("no artifact {key} in the local store")));
      }

      self.inner.pin(name, &key).map_err(to_py)
    })
  }

  /// Lists the pins.
  ///
  /// Returns:
  ///     Every pin as a `(name, key)` pair.
  ///
  /// Raises:
  ///     StoreError: The store cannot be read.
  ///
  /// Example:
  ///     >>> store.pins()
  ///     [('kept', '5c1f...')]
  fn pins(&self, py: Python<'_>) -> PyResult<Vec<(String, PyKey)>> {
    let pins = py.detach(|| self.inner.pins()).map_err(to_py)?;

    Ok(pins.into_iter().map(|(name, key)| (name, PyKey(key))).collect())
  }

  /// Hashes a file outside the store, once: the result is cached until the file's size or change time moves.
  ///
  /// Args:
  ///     path: The file.
  ///
  /// Returns:
  ///     The file's BLAKE3 as 64 hex characters, usable as a recipe input.
  ///
  /// Raises:
  ///     StoreError: The file cannot be read, or it changed while it was being hashed.
  ///
  /// Example:
  ///     >>> store.fingerprint('resultsZAB_NR.mat')
  ///     '9bc8f71b...'
  fn fingerprint(&self, py: Python<'_>, path: PathBuf) -> PyResult<String> {
    let key = py.detach(move || self.inner.fingerprint(path)).map_err(to_py)?;

    Ok(key.to_hex())
  }

  /// Removes the staging directories interrupted producers left behind, never one a live producer is using.
  ///
  /// Returns:
  ///     The number of staging directories removed.
  ///
  /// Raises:
  ///     StoreError: The staging area cannot be read or cleared.
  ///
  /// Example:
  ///     >>> store.sweep_staging()
  ///     0
  fn sweep_staging(&self, py: Python<'_>) -> PyResult<usize> {
    py.detach(|| self.inner.sweep_staging()).map_err(to_py)
  }

  /// Hashes one group of an artifact's files: what a downstream recipe takes as input to read only that group.
  ///
  /// Re-producing the artifact with that group's bytes unchanged leaves the group hash, and so everything
  /// downstream of it, unchanged. Only the artifact's manifest is read: no file is hashed again, and an artifact
  /// held only by the remote tier is not downloaded.
  ///
  /// Args:
  ///     key: The artifact's key.
  ///     prefix: The files' common path prefix; end it with `/` to name a directory, as in `'samples/'`.
  ///
  /// Returns:
  ///     A key (64 hex characters) over the prefix and each matching file's path, size and BLAKE3.
  ///
  /// Raises:
  ///     StoreError: `key` is not a key, the store does not hold the artifact, or its manifest does not read. The
  ///         files are not verified here: reading the artifact (`artifact`, `path`) does that.
  ///
  /// Example:
  ///     >>> store.group_hash(key, 'samples/')
  ///     '2e7ccf5b...'
  fn group_hash(&self, py: Python<'_>, key: PyKey, prefix: &str) -> PyResult<String> {
    let PyKey(key) = key;

    // The group hash is a function of the manifest alone, so the files are neither verified nor fetched.
    let manifest = py.detach(|| self.inner.manifest(&key)).map_err(to_py)?;
    let manifest = manifest.ok_or_else(|| to_py(format!("no artifact {key} in the store")))?;

    Ok(manifest.group_hash(prefix).to_hex())
  }

  /// The store as the call that opens it: `Store('<root>')`.
  ///
  /// Returns:
  ///     The text, with the root quoted as Python quotes a string.
  ///
  /// Example:
  ///     >>> Store('/tmp/store')
  ///     Store('/tmp/store')
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Store({})",
      crate::convert::repr(py, self.inner.root().to_string_lossy())?
    ))
  }
}
