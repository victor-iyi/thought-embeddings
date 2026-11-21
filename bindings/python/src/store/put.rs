//! `Store.put_bytes` and `Store.put_many`: caller's bytes published as artifacts, keyed on name, content and parameters.

use std::path::{Path, PathBuf};

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use the::store::{Artifact, Cancel, Determinism, FileEntry, Manifest, Outcome, Producer, Recipe, Store, StoreError};

use super::to_py;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::task::{PyTask, start_thread};

// The output is the caller's bytes and nothing else, so no dependency can change it: a constant closure keeps the key
// stable across lockfile changes, where `Producer::built_in` would re-key every artifact on any dependency bump.
/// The producer of `Store.put_bytes` artifacts, as (name, version, closure); changing any of them re-keys them all.
const PUT_BYTES: (&str, &str, &str) = ("the-py/put_bytes", "3", "content-only");

/// An outcome as the store serialises it: `'created'`, `'hit'`, `'fetched'` or `'raced'`.
fn outcome_name(outcome: Outcome) -> String {
  serde_json::to_value(outcome)
    .ok()
    .and_then(|value| value.as_str().map(str::to_owned))
    .unwrap_or_default()
}

/// A file's name and parameters checked: its path as the manifest records it, in both forms, and the parameters.
///
/// The key names the file as the manifest records it, so two spellings of one path are one artifact.
///
/// # Errors
///
/// `StoreError` if `name` is refused or `params_json` is not JSON.
fn checked(name: &str, params_json: &str) -> PyResult<(PathBuf, String, serde_json::Value)> {
  let params: serde_json::Value = serde_json::from_str(params_json).map_err(to_py)?;
  let relative = Manifest::check_path(name).map_err(to_py)?.to_path_buf();

  let canonical = relative
    .components()
    .map(|part| part.as_os_str().to_string_lossy())
    .collect::<Vec<_>>()
    .join("/");

  Ok((relative, canonical, params))
}

/// The recipe of a file: its kind, its name, the BLAKE3 of its content and its parameters.
///
/// # Errors
///
/// `StoreError` if the parameters cannot be recorded.
fn recipe_of(kind: &str, canonical: &str, content: &blake3::Hash, params: &serde_json::Value) -> PyResult<Recipe> {
  let (producer, version, closure) = PUT_BYTES;

  Recipe::new(kind, Producer::with_closure(producer, version, closure))
    .params(&serde_json::json!({ "name": canonical, "blake3": content.to_hex().as_str(), "params": params }))
    .map_err(to_py)
}

/// Publishes `bytes` under `recipe`, or finds them: the content was hashed by the caller, so the store skips a pass.
///
/// # Errors
///
/// The store's, as [`Store::get_or_create_prehashed`] gives them.
fn publish(
  store: &Store,
  recipe: &Recipe,
  relative: &Path,
  canonical: &str,
  bytes: &[u8],
  content: blake3::Hash,
) -> Result<(Artifact, Outcome), StoreError> {
  store.get_or_create_prehashed(recipe, Determinism::Exact, |dir| {
    let path = dir.join(relative);

    if let Some(parent) = path.parent() {
      std::fs::create_dir_all(parent)?;
    }

    std::fs::write(path, bytes)?;

    Ok(vec![FileEntry {
      path: canonical.to_owned(),
      bytes: u64::try_from(bytes.len())?,
      blake3: content.into(),
    }])
  })
}

/// `Store.put_bytes`: one file published, as its key and how it was obtained.
///
/// # Errors
///
/// `StoreError` as the checks and the store give them.
pub(super) fn put_bytes(
  py: Python<'_>,
  store: &Store,
  kind: &str,
  name: &str,
  data: &Bound<'_, PyBytes>,
  params_json: &str,
) -> PyResult<(String, String)> {
  let (relative, canonical, params) = checked(name, params_json)?;

  // `bytes` objects are immutable and `data` keeps this one alive, so the buffer is read in place off the GIL.
  let bytes: &[u8] = data.as_bytes();
  let content = py.detach(|| blake3::Hasher::new().update_rayon(bytes).finalize());
  let recipe = recipe_of(kind, &canonical, &content, &params)?;

  let (artifact, outcome) = py
    .detach(|| publish(store, &recipe, &relative, &canonical, bytes, content))
    .map_err(to_py)?;

  Ok((artifact.key().to_hex(), outcome_name(outcome)))
}

/// A file's content: a `bytes` object read in place, or a copy of any other buffer.
enum Data {
  /// An immutable `bytes` object, held, so its content is read without the interpreter and without a copy.
  Held(PyBackedBytes),
  /// A copy made with the interpreter attached.
  Copied(Vec<u8>),
}

impl Data {
  /// The content, read from `buffer`: `bytes` in place, anything else copied once.
  ///
  /// # Errors
  ///
  /// `TypeError` unless `buffer` is a C-contiguous buffer.
  fn of(py: Python<'_>, buffer: &Bound<'_, PyAny>) -> PyResult<Self> {
    if let Ok(bytes) = buffer.cast::<PyBytes>() {
      return Ok(Self::Held(PyBackedBytes::from(bytes.clone())));
    }

    // A writable buffer could change under the hash, so it is copied once. A flat byte view of it is what a
    // C-contiguous buffer gives, and what any other refuses.
    let flat = py
      .import("builtins")?
      .getattr("memoryview")?
      .call1((buffer,))
      .and_then(|view| view.call_method1("cast", ("B",)))
      .map_err(|_| {
        PyTypeError::new_err("data must be a C-contiguous buffer (bytes, bytearray, memoryview or an array)")
      })?;

    Ok(Self::Copied(PyBuffer::<u8>::get(&flat)?.to_vec(py)?))
  }

  /// The content.
  fn bytes(&self) -> &[u8] {
    match self {
      Self::Held(bytes) => bytes,
      Self::Copied(bytes) => bytes,
    }
  }
}

/// One item of `Store.put_many`, checked: where it goes and what it holds.
struct Item {
  /// The artifact kind.
  kind: String,
  /// The file's path in the artifact's own form.
  relative: PathBuf,
  /// The same path as the manifest and the key record it.
  canonical: String,
  /// The parameters that are part of the key.
  params: serde_json::Value,
  /// The content.
  data: Data,
}

/// The items of `Store.put_many`, every name and parameter set checked before any is returned.
///
/// # Errors
///
/// `StoreError` for a refused name or parameters that are not JSON; `TypeError` for an item that is not a tuple of
/// `(kind, name, data)` or `(kind, name, data, params_json)`, or data that is not a C-contiguous buffer.
fn items_of(py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<Vec<Item>> {
  let wrong = || PyTypeError::new_err("each item is (kind, name, data) or (kind, name, data, params_json)");

  items
    .try_iter()?
    .map(|item| {
      let item = item?;

      let (kind, name, data, params_json) = item
        .extract::<(String, String, Bound<'_, PyAny>, String)>()
        .or_else(|_| {
          item
            .extract::<(String, String, Bound<'_, PyAny>)>()
            .map(|(kind, name, data)| (kind, name, data, "{}".to_owned()))
        })
        .map_err(|_| wrong())?;

      let (relative, canonical, params) = checked(&name, &params_json)?;

      Ok(Item {
        kind,
        relative,
        canonical,
        params,
        data: Data::of(py, &data)?,
      })
    })
    .collect()
}

/// The body of `put_many` and `start_put_many`: every item hashed on all cores, then published one after another.
fn publishing(
  store: Store,
  items: Vec<Item>,
) -> impl FnOnce(&Cancel) -> PyResult<Vec<(String, String)>> + Send + 'static {
  move |cancel: &Cancel| {
    cancel.check().map_err(to_py)?;

    let hashes: Vec<blake3::Hash> = items
      .par_iter()
      .map(|item| blake3::Hasher::new().update_rayon(item.data.bytes()).finalize())
      .collect();

    let recipes = items
      .iter()
      .zip(&hashes)
      .map(|(item, hash)| recipe_of(&item.kind, &item.canonical, hash, &item.params))
      .collect::<PyResult<Vec<Recipe>>>()?;

    let mut seen = std::collections::HashSet::with_capacity(items.len());
    let mut rows = Vec::with_capacity(items.len());

    // One key after another, never from a parallel loop: a publish takes the key's lock, and publishing in order
    // keeps `created` and `raced` from depending on timing. A key repeated in the list is published once; the rows
    // after the first find it, as serial `put_bytes` calls would.
    for ((item, hash), recipe) in items.iter().zip(hashes).zip(&recipes) {
      cancel.check().map_err(to_py)?;

      let key = recipe.key();

      if !seen.insert(key) {
        rows.push((key.to_hex(), outcome_name(Outcome::Hit)));

        continue;
      }

      let (artifact, outcome) =
        publish(&store, recipe, &item.relative, &item.canonical, item.data.bytes(), hash).map_err(to_py)?;

      rows.push((artifact.key().to_hex(), outcome_name(outcome)));
    }

    Ok(rows)
  }
}

/// `Store.put_many`: every item checked, hashed on all cores and published one after another.
///
/// # Errors
///
/// As [`items_of`] and the store give them, and `KeyboardInterrupt` when Ctrl-C stops the call.
pub(super) fn put_many(
  py: Python<'_>,
  store: &Store,
  items: &Bound<'_, PyAny>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Vec<(String, String)>> {
  let items = items_of(py, items)?;
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (publishing(store.clone(), items), cancel.clone());

  run_cancellable(py, "put-many", &cancel, std::convert::identity, move || body(&watch))
}

/// Starts `put_many` and returns its `Task` at once: the files are hashed and published on a Task thread.
///
/// # Errors
///
/// As [`put_many`]'s checks, and `RuntimeError` outside a running loop.
pub(super) fn start_put_many(
  py: Python<'_>,
  store: &Store,
  items: &Bound<'_, PyAny>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = publishing(store.clone(), items_of(py, items)?);

  start_thread(py, "put-many", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let rows = body(cancel)?;

    Ok(Box::new(move |py| Ok(rows.into_pyobject(py)?.into_any().unbind())))
  })
}
