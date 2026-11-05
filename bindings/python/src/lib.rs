//! Python bindings: the native module `zte_rs._zte_rs`, re-exported by the pure-Python package `zte_rs`.
//!
//! Every function here is a thin wrapper over a library crate, so the Python API and the CLI never diverge. Calls that
//! touch the disk release the interpreter (`Python::detach`), and the module declares itself safe for free-threaded
//! Python (`gil_used = false`).

// PyO3's attribute macros expand to `unsafe` FFI glue inside this crate.
#![allow(unsafe_code)]

use std::path::PathBuf;

use zte::CRATES;
use zte::store::{Determinism, DirTier, Key, Producer, Recipe};

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

create_exception!(_zte_rs, StoreError, PyException, "An error raised by the zte-rs store.");

fn to_py(error: impl std::fmt::Display) -> PyErr {
  StoreError::new_err(error.to_string())
}

fn parse_key(text: &str) -> PyResult<Key> {
  text.parse().map_err(to_py)
}

/// Where every crate stands against the implementation plan.
#[pyfunction]
fn crates(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
  CRATES
    .iter()
    .map(|status| {
      let dict = PyDict::new(py);
      dict.set_item("name", status.name)?;
      dict.set_item("phase", status.phase)?;
      dict.set_item("built", status.built)?;
      dict.set_item("summary", status.summary)?;
      Ok(dict)
    })
    .collect()
}

/// The content-addressed store.
#[pyclass(name = "Store", module = "zte_rs", frozen)]
struct PyStore {
  inner: zte::store::Store,
}

#[pymethods]
impl PyStore {
  /// Opens (and creates if needed) a store, optionally backed by a directory used as the remote tier.
  #[new]
  #[pyo3(signature = (root, remote = None))]
  fn new(root: PathBuf, remote: Option<PathBuf>) -> PyResult<Self> {
    let store = zte::store::Store::open(root).map_err(to_py)?;
    let inner = match remote {
      Some(remote) => store.with_remote(DirTier::open(remote).map_err(to_py)?),
      None => store,
    };
    Ok(Self { inner })
  }

  /// Counts: artifacts, bytes, pins, stale staging, quarantine and the remote tier.
  fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let status = py.detach(|| self.inner.status()).map_err(to_py)?;
    let dict = PyDict::new(py);
    dict.set_item("root", status.root)?;
    dict.set_item("artifacts", status.artifacts)?;
    dict.set_item("bytes", status.bytes)?;
    dict.set_item("pins", status.pins)?;
    dict.set_item("stale_staging", status.stale_staging)?;
    dict.set_item("quarantined", status.quarantined)?;
    dict.set_item("remote", status.remote)?;
    Ok(dict)
  }

  /// Keys of every published artifact, oldest first.
  fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
    let manifests = py.detach(|| self.inner.list()).map_err(to_py)?;
    Ok(manifests.into_iter().map(|m| m.key.to_hex()).collect())
  }

  /// Stores `data` as the single file `name` of an artifact of `kind`. The key covers `kind`, `name`, the BLAKE3 of
  /// `data` and `params_json`, so the same bytes are stored once and different bytes never collide.
  /// Returns `(key, outcome)` where outcome is `'created'`, `'hit'`, `'fetched'` or `'raced'`.
  #[pyo3(signature = (kind, name, data, params_json = "{}"))]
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
  #[pyo3(signature = (key, force = false))]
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
      return Err(StoreError::new_err(format!("no artifact {key} in the local store")));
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

/// The native module.
#[pymodule(gil_used = false)]
fn _zte_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
  m.add("__version__", env!("CARGO_PKG_VERSION"))?;
  m.add("StoreError", m.py().get_type::<StoreError>())?;
  m.add_class::<PyStore>()?;
  m.add_function(wrap_pyfunction!(crates, m)?)?;
  Ok(())
}
