//! `thought_embeddings.store`: the content-addressed store, as the Python classes [`PyStore`] (`Store`),
//! [`StoreStatus`] and [`StoreError`].
//!
//! Every method wraps one call on [`the::store::Store`] and releases the interpreter while it touches
//! the disk. Keys cross the boundary as 64 hex characters and outcomes as the lower-case names the store serialises
//! (`'created'`, `'hit'`, ...), so Python never sees a Rust type it cannot print.

use std::path::PathBuf;

use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use the::store::{Determinism, DirTier, FileEntry, Key, Producer, Recipe};

/// An error raised by the store.
///
/// Raised for a refused path, a bad key, a missing artifact, a failed verification or an I/O failure. Its text is
/// the store's message.
///
/// Example:
///     >>> try:
///     ...     store.verify('not-a-key')
///     ... except StoreError as error:
///     ...     print(error)
///     not a valid key: "not-a-key"
// A class rather than `create_exception!`, so it is recorded in the library and appears in the generated stub.
#[pyclass(extends = PyException, module = "thought_embeddings.store", frozen)]
pub(crate) struct StoreError {
  /// The message `str(error)` returns.
  message: String,
}

#[pymethods]
impl StoreError {
  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(StoreError('no such pin'))
  ///     'no such pin'
  #[new]
  fn new(message: String) -> Self {
    Self { message }
  }

  /// The store's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  fn __str__(&self) -> &str {
    &self.message
  }
}

/// Wraps any displayable error as a Python `StoreError` whose message is the error's `Display` text.
///
/// # Arguments
///
/// * `error` - The failure to report: a [`the::store::StoreError`], a serde error, or a message.
pub(crate) fn to_py(error: impl std::fmt::Display) -> PyErr {
  PyErr::new::<StoreError, _>(error.to_string())
}

// The output is the caller's bytes and nothing else, so no dependency can change it: a constant closure keeps the key
// stable across lockfile changes, where `Producer::built_in` would re-key every artifact on any dependency bump.
/// The producer of `Store.put_bytes` artifacts, as (name, version, closure); changing any of them re-keys them all.
const PUT_BYTES: (&str, &str, &str) = ("the-py/put_bytes", "3", "content-only");

/// Parses a key written as 64 hex characters.
///
/// # Arguments
///
/// * `text` - The key as Python passed it.
///
/// # Errors
///
/// A `StoreError` naming `text` if it is not 64 hex characters.
fn parse_key(text: &str) -> PyResult<Key> {
  text.parse().map_err(to_py)
}

/// Counts reported by `Store.status`.
///
/// Example:
///     >>> status = store.status()
///     >>> status.artifacts, status.pins
///     (0, 0)
#[pyclass(module = "thought_embeddings.store", frozen, get_all)]
pub(crate) struct StoreStatus {
  /// The store's root directory.
  root: PathBuf,
  /// Published artifacts whose manifest reads.
  artifacts: usize,
  /// Published artifacts whose manifest does not parse; verifying them quarantines them.
  unreadable: usize,
  /// Bytes the artifacts occupy.
  bytes: u64,
  /// Named pins.
  pins: usize,
  /// Staging directories left behind by interrupted producers.
  stale_staging: usize,
  /// Artifacts moved aside after failing verification.
  quarantined: usize,
  /// The remote tier, if one is attached.
  remote: Option<String>,
}

#[pymethods]
impl StoreStatus {
  /// The root, artifact count and size, as Python would spell them.
  ///
  /// Returns:
  ///     The text, with the root quoted as Python quotes a string.
  ///
  /// Example:
  ///     >>> Store('/tmp/store').status()
  ///     StoreStatus(root='/tmp/store', artifacts=0, bytes=0)
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "StoreStatus(root={}, artifacts={}, bytes={})",
      crate::convert::repr(py, self.root.to_string_lossy())?,
      self.artifacts,
      self.bytes
    ))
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
  pub(crate) inner: the::store::Store,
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
  /// Example:
  ///     >>> store = Store(tempfile.mkdtemp(), remote='/mnt/shared/the-store')
  #[new]
  #[pyo3(signature = (root = None, remote = None))]
  fn new(root: Option<PathBuf>, remote: Option<PathBuf>) -> PyResult<Self> {
    let root = match root {
      Some(root) => root,
      None => {
        crate::anchor_workspace();
        the::store::default_root()
      }
      .map_err(to_py)?,
    };

    let store = the::store::Store::open(root).map_err(to_py)?;

    let inner = match remote {
      Some(remote) => store.with_remote(DirTier::open(remote).map_err(to_py)?),
      None => store,
    };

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

    Ok(StoreStatus {
      root: status.root,
      artifacts: status.artifacts,
      unreadable: status.unreadable,
      bytes: status.bytes,
      pins: status.pins,
      stale_staging: status.stale_staging,
      quarantined: status.quarantined,
      remote: status.remote,
    })
  }

  /// Lists every published artifact.
  ///
  /// Returns:
  ///     The artifacts' keys (64 hex characters), oldest first.
  ///
  /// Raises:
  ///     StoreError: The store cannot be read.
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
  #[pyo3(signature = (kind, name, data, params_json = "{}")
    -> "tuple[str, typing.Literal['created', 'hit', 'fetched', 'raced']]")]
  fn put_bytes(
    &self,
    py: Python<'_>,
    kind: &str,
    name: &str,
    data: &Bound<'_, PyBytes>,
    params_json: &str,
  ) -> PyResult<(String, String)> {
    let params: serde_json::Value = serde_json::from_str(params_json).map_err(to_py)?;
    let relative = the::store::Manifest::check_path(name).map_err(to_py)?.to_path_buf();

    // The key names the file as the manifest records it, so two spellings of one path are one artifact.
    let canonical = relative
      .components()
      .map(|part| part.as_os_str().to_string_lossy())
      .collect::<Vec<_>>()
      .join("/");

    // `bytes` objects are immutable and `data` keeps this one alive, so the buffer is read in place off the GIL.
    let bytes: &[u8] = data.as_bytes();
    let content = py.detach(|| blake3::Hasher::new().update_rayon(bytes).finalize());
    let (producer, version, closure) = PUT_BYTES;

    let recipe = Recipe::new(kind, Producer::with_closure(producer, version, closure))
      .params(&serde_json::json!({ "name": canonical, "blake3": content.to_hex().as_str(), "params": params }))
      .map_err(to_py)?;

    let (artifact, outcome) = py
      .detach(|| {
        // The content was hashed above; handing the entry over spares the store a second pass over the file.
        self.inner.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
          let path = dir.join(&relative);

          if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
          }

          std::fs::write(path, bytes)?;

          Ok(vec![FileEntry {
            path: canonical.clone(),
            bytes: u64::try_from(bytes.len())?,
            blake3: content.into(),
          }])
        })
      })
      .map_err(to_py)?;

    let outcome = serde_json::to_value(outcome).map_err(to_py)?;

    Ok((artifact.key().to_hex(), outcome.as_str().unwrap_or_default().to_owned()))
  }

  /// Finds one file of a verified artifact.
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
  fn path(&self, py: Python<'_>, key: &str, name: &str) -> PyResult<Option<PathBuf>> {
    let key = parse_key(key)?;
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
  #[pyo3(signature = (key, force = false) -> "typing.Literal['hashed', 'stamped']")]
  fn verify(&self, py: Python<'_>, key: &str, force: bool) -> PyResult<String> {
    let key = parse_key(key)?;
    let how = py.detach(|| self.inner.verify(&key, force)).map_err(to_py)?;
    let how = serde_json::to_value(how).map_err(to_py)?;

    Ok(how.as_str().unwrap_or_default().to_owned())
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
  fn pin(&self, py: Python<'_>, name: &str, key: &str) -> PyResult<()> {
    let key = parse_key(key)?;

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
  fn pins(&self, py: Python<'_>) -> PyResult<Vec<(String, String)>> {
    let pins = py.detach(|| self.inner.pins()).map_err(to_py)?;

    Ok(pins.into_iter().map(|(name, key)| (name, key.to_hex())).collect())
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
  /// downstream of it, unchanged.
  ///
  /// Args:
  ///     key: The artifact's key.
  ///     prefix: The files' common path prefix; end it with `/` to name a directory, as in `'samples/'`.
  ///
  /// Returns:
  ///     A key (64 hex characters) over the prefix and each matching file's path, size and BLAKE3.
  ///
  /// Raises:
  ///     StoreError: `key` is not a key, or the store does not hold the artifact; one that fails verification is
  ///         quarantined first, so it is reported as not held.
  ///
  /// Example:
  ///     >>> store.group_hash(key, 'samples/')
  ///     '2e7ccf5b...'
  fn group_hash(&self, py: Python<'_>, key: &str, prefix: &str) -> PyResult<String> {
    let key = parse_key(key)?;
    let artifact = py.detach(|| self.inner.get(&key)).map_err(to_py)?;
    let artifact = artifact.ok_or_else(|| to_py(format!("no artifact {key} in the store")))?;

    Ok(artifact.manifest.group_hash(prefix).to_hex())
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
