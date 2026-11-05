//! Python bindings: the native module `zte.zte`, re-exported by the package `zte` (`from zte import Store`).
//!
//! Every function here is a thin wrapper over a library crate, so the Python API and the CLI never diverge. Calls that
//! touch the disk release the interpreter (`Python::detach`), and the module declares itself safe for free-threaded
//! Python (`gil_used = false`).

// PyO3's attribute macros expand to `unsafe` FFI glue inside this crate.
#![allow(unsafe_code)]

use std::path::PathBuf;

use zte::CRATES;
use zte::store::{Determinism, DirTier, Key, Producer, Recipe};

use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// An error raised by the zte-rs store.
// A class rather than `create_exception!`, so it is recorded in the library and appears in the generated stub.
#[pyclass(extends = PyException, module = "zte", frozen)]
struct StoreError {
  message: String,
}

#[pymethods]
impl StoreError {
  #[new]
  fn new(message: String) -> Self {
    Self { message }
  }

  fn __str__(&self) -> &str {
    &self.message
  }
}

fn to_py(error: impl std::fmt::Display) -> PyErr {
  PyErr::new::<StoreError, _>(error.to_string())
}

fn parse_key(text: &str) -> PyResult<Key> {
  text.parse().map_err(to_py)
}

/// Where one crate stands against the implementation plan.
#[pyclass(module = "zte", frozen, get_all)]
struct CrateStatus {
  /// The crate's name, for example `zte-store`.
  name: &'static str,
  /// The implementation phase that builds it.
  phase: u8,
  /// Whether that phase's gate has passed.
  built: bool,
  /// One line on what the crate does.
  summary: &'static str,
}

#[pymethods]
impl CrateStatus {
  fn __repr__(&self) -> String {
    format!(
      "CrateStatus(name={:?}, phase={}, built={})",
      self.name, self.phase, self.built
    )
  }
}

/// Where every crate stands against the implementation plan.
#[pyfunction]
fn crates() -> Vec<CrateStatus> {
  CRATES
    .iter()
    .map(|status| CrateStatus {
      name: status.name,
      phase: status.phase,
      built: status.built,
      summary: status.summary,
    })
    .collect()
}

/// Counts reported by `Store.status`.
#[pyclass(module = "zte", frozen, get_all)]
struct StoreStatus {
  /// The store's root directory.
  root: PathBuf,
  /// Published artifacts.
  artifacts: usize,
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
  fn __repr__(&self) -> String {
    format!(
      "StoreStatus(root={:?}, artifacts={}, bytes={})",
      self.root.display().to_string(),
      self.artifacts,
      self.bytes
    )
  }
}

/// The content-addressed store.
#[pyclass(name = "Store", module = "zte", frozen)]
struct PyStore {
  inner: zte::store::Store,
}

#[pymethods]
impl PyStore {
  /// Opens (and creates if needed) a store, optionally backed by a directory used as the remote tier. Without a root it
  /// opens the store `zte-rs` would: `$ZTE_STORE`, the checkout's `res/store`, or the user's data directory.
  #[new]
  #[pyo3(signature = (root = None, remote = None))]
  fn new(root: Option<PathBuf>, remote: Option<PathBuf>) -> PyResult<Self> {
    let root = match root {
      Some(root) => root,
      None => zte::store::default_root().map_err(to_py)?,
    };
    let store = zte::store::Store::open(root).map_err(to_py)?;
    let inner = match remote {
      Some(remote) => store.with_remote(DirTier::open(remote).map_err(to_py)?),
      None => store,
    };
    Ok(Self { inner })
  }

  /// Counts: artifacts, bytes, pins, stale staging, quarantine and the remote tier.
  fn status(&self, py: Python<'_>) -> PyResult<StoreStatus> {
    let status = py.detach(|| self.inner.status()).map_err(to_py)?;
    Ok(StoreStatus {
      root: status.root,
      artifacts: status.artifacts,
      bytes: status.bytes,
      pins: status.pins,
      stale_staging: status.stale_staging,
      quarantined: status.quarantined,
      remote: status.remote,
    })
  }

  /// Keys of every published artifact, oldest first.
  fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
    let manifests = py.detach(|| self.inner.list()).map_err(to_py)?;
    Ok(manifests.into_iter().map(|m| m.key.to_hex()).collect())
  }

  /// Stores `data` as the single file `name` of an artifact of `kind`. The key covers `kind`, `name`, the BLAKE3 of
  /// `data` and `params_json`, so the same bytes are stored once and different bytes never collide.
  /// Returns `(key, outcome)` where outcome is `'created'`, `'hit'`, `'fetched'` or `'raced'`.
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
    let relative = zte::store::Manifest::check_path(name).map_err(to_py)?.to_path_buf();
    let bytes = data.as_bytes().to_vec();
    let content = py.detach(|| blake3::Hasher::new().update_rayon(&bytes).finalize());
    let recipe = Recipe::new(kind, Producer::built_in("zte-py/put_bytes", "2"))
      .params(&serde_json::json!({ "name": name, "blake3": content.to_hex().as_str(), "params": params }))
      .map_err(to_py)?;
    let (artifact, outcome) = py
      .detach(|| {
        self.inner.get_or_create(&recipe, Determinism::Exact, |dir| {
          let path = dir.join(&relative);
          if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
          }
          std::fs::write(path, &bytes)?;
          Ok(())
        })
      })
      .map_err(to_py)?;
    let outcome = serde_json::to_value(outcome).map_err(to_py)?;
    Ok((artifact.key().to_hex(), outcome.as_str().unwrap_or_default().to_owned()))
  }

  /// Absolute path of `name` inside the verified artifact `key`, or `None` if the store does not hold it.
  fn path(&self, py: Python<'_>, key: &str, name: &str) -> PyResult<Option<PathBuf>> {
    let key = parse_key(key)?;
    let artifact = py.detach(|| self.inner.get(&key)).map_err(to_py)?;
    artifact.map(|a| a.path(name)).transpose().map_err(to_py)
  }

  /// Verifies an artifact; returns `'hashed'` or `'stamped'`.
  #[pyo3(signature = (key, force = false) -> "typing.Literal['hashed', 'stamped']")]
  fn verify(&self, py: Python<'_>, key: &str, force: bool) -> PyResult<String> {
    let key = parse_key(key)?;
    let how = py.detach(|| self.inner.verify(&key, force)).map_err(to_py)?;
    let how = serde_json::to_value(how).map_err(to_py)?;
    Ok(how.as_str().unwrap_or_default().to_owned())
  }

  /// Pins an artifact so garbage collection keeps it and its inputs. Fails if the store does not hold it.
  fn pin(&self, py: Python<'_>, name: &str, key: &str) -> PyResult<()> {
    let key = parse_key(key)?;
    if !self.inner.contains(&key) {
      return Err(to_py(format!("no artifact {key} in the local store")));
    }
    py.detach(|| self.inner.pin(name, &key)).map_err(to_py)
  }

  /// All pins as `(name, key)` pairs.
  fn pins(&self, py: Python<'_>) -> PyResult<Vec<(String, String)>> {
    let pins = py.detach(|| self.inner.pins()).map_err(to_py)?;
    Ok(pins.into_iter().map(|(name, key)| (name, key.to_hex())).collect())
  }

  fn __repr__(&self) -> String {
    format!("Store('{}')", self.inner.root().display())
  }
}

/// zte: thought embeddings from EEG, built natively in Rust.
// The Cargo lib stays `_zte` so it cannot clash with the `zte` facade crate it depends on; Python sees `zte`.
// Declarative, so every export is recorded in the library for `tools/stub-gen` to read back.
#[pymodule(name = "zte", gil_used = false)]
mod _zte {
  #[pymodule_export]
  use super::{CrateStatus, PyStore, StoreError, StoreStatus, crates};

  /// The package version.
  #[expect(non_upper_case_globals, reason = "Python's name for a module's version")]
  #[pymodule_export]
  const __version__: &str = env!("CARGO_PKG_VERSION");
}
