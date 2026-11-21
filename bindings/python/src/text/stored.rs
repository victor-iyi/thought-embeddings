//! `TextTargets`: one text artifact's vectors and ids as read-only arrays over the mapped files, and the piece counts.

use std::sync::Arc;

use pyo3::prelude::*;
use the::hub::Registry;
use the::store::{Cancel, Key, Outcome, Store};
use the::text::TextError as Error;
use the::verdict::artifacts::text::{TEXT_IDS, TEXT_VECTORS, TextLevel};

use super::{DatasetArg, to_py_text, view_of};
use crate::cancel::run_cancellable;
use crate::compute::process_settings;
use crate::convert::plain;
use crate::store::to_py;
use crate::task::{PyTask, start_thread};
use crate::view::{NdArray, Record, array};

/// The name an outcome has in Python.
pub(super) const fn outcome_name(outcome: Outcome) -> &'static str {
  match outcome {
    Outcome::Hit => "hit",
    Outcome::Fetched => "fetched",
    Outcome::Created => "created",
    Outcome::Raced => "raced",
  }
}

/// What a `text.targets` artifact holds, mapped once and shared by every array handed out.
pub(crate) struct Held {
  /// The artifact's key.
  key: Key,
  /// The group hash of its vectors, what a run's bill records.
  vectors_key: Key,
  /// Whether it was made now or found.
  outcome: &'static str,
  /// The vectors' width.
  dim: usize,
  /// The card as JSON.
  card: serde_json::Value,
  /// The content ids, one per text.
  ids: the::store::Npy,
  /// The vectors, `(texts, dim)` `float32`.
  vectors: the::store::Npy,
}

/// One unit-length vector per text of a dataset at one level, under one registry model.
///
/// `ids` and `vectors` are read-only views of the stored files, without a copy; they keep the mapping alive.
///
/// Example:
///     >>> targets = text.targets(store, 'demo', model='tiny-bert')
///     >>> targets.vectors.shape == (len(targets), targets.dim)
///     True
#[pyclass(name = "TextTargets", module = "thought_embeddings.text", frozen)]
pub(crate) struct PyTextTargets {
  /// The mapped artifact.
  inner: Arc<Held>,
}

#[pymethods]
impl PyTextTargets {
  /// The artifact's key, as 64 hex characters: what a run keys on.
  #[getter]
  fn key(&self) -> String {
    self.inner.key.to_hex()
  }

  /// The group hash of the vectors, as 64 hex characters: what a run's bill records.
  #[getter]
  fn vectors_key(&self) -> String {
    self.inner.vectors_key.to_hex()
  }

  /// Whether the targets were `created` now or found (`hit`, or `fetched` from the remote tier).
  #[getter]
  fn outcome(&self) -> &'static str {
    self.inner.outcome
  }

  /// The vectors' width.
  #[getter]
  fn dim(&self) -> usize {
    self.inner.dim
  }

  /// The content id of each text, rising: the row of `vectors` it belongs to.
  ///
  /// Returns:
  ///     The ids, read-only.
  #[getter]
  fn ids<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u64>> {
    array(py, &self.inner, |held| held.ids.as_slice::<u64>().map_err(to_py), &[])
  }

  /// One unit-length vector per text, in the order of `ids`.
  ///
  /// Returns:
  ///     The vectors, `(len(ids), dim)`, read-only.
  #[getter]
  fn vectors<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, f32>> {
    array(
      py,
      &self.inner,
      |held| held.vectors.as_slice::<f32>().map_err(to_py),
      &[self.inner.dim],
    )
  }

  /// What made the vectors: the model's name, commit and licence, how it loaded, and its parity record or None.
  ///
  /// Returns:
  ///     The card.
  #[getter]
  fn card<'py>(&self, py: Python<'py>) -> PyResult<Record<'py>> {
    plain(py, &self.inner.card).map(Record)
  }

  /// The number of texts.
  fn __len__(&self) -> usize {
    self.inner.ids.len()
  }

  /// The targets as Python would spell a constructor call: the key, the number of texts and the width.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "TextTargets(key={:?}, texts={}, dim={})",
      &self.inner.key.to_hex()[..8],
      self.inner.ids.len(),
      self.inner.dim
    )
  }
}

/// The body of `targets` and `start_targets`: the view found, the texts read, the targets built or found and mapped.
pub(super) fn targeting(
  store: Store,
  dataset: DatasetArg,
  model: String,
  level: TextLevel,
  tasks: Option<Vec<String>>,
) -> impl FnOnce(&Cancel) -> PyResult<Held> + Send + 'static {
  move |cancel: &Cancel| {
    let view = view_of(&store, &dataset, tasks.as_deref())?;
    let texts = the::text::Texts::of_view(&view, level);

    let registry = Registry::find().map_err(super::to_py_model)?;
    let entry = registry.get(&model).map_err(super::to_py_model)?;
    let settings = process_settings(Some(&store)).map_err(crate::compute::to_py_compute)?;
    let compute = the::compute::Compute::resolve(Some("flex"), &settings).map_err(crate::compute::to_py_compute)?;

    let stored = the::text::targets(&store, entry, &texts, level, &compute, cancel).map_err(to_py_text)?;
    let mapped = |relative: &str| -> Result<_, Error> {
      let path = stored.artifact.path(relative)?;

      Ok(the::store::Npy::open(path)?)
    };

    Ok(Held {
      key: stored.key(),
      vectors_key: stored.vectors(),
      outcome: outcome_name(stored.outcome),
      dim: stored.dim,
      card: stored.card().map_err(to_py_text)?,
      ids: mapped(TEXT_IDS).map_err(to_py_text)?,
      vectors: mapped(TEXT_VECTORS).map_err(to_py_text)?,
    })
  }
}

/// Builds (or finds) the targets, on a worker thread.
///
/// # Errors
///
/// The errors `targets` lists.
pub(super) fn build<F>(py: Python<'_>, body: F, cancel: &Cancel) -> PyResult<PyTextTargets>
where
  F: FnOnce(&Cancel) -> PyResult<Held> + Send + 'static,
{
  let watch = cancel.clone();

  crate::anchor_workspace();

  let held = run_cancellable(py, "targets", cancel, std::convert::identity, move || body(&watch))?;

  Ok(PyTextTargets { inner: Arc::new(held) })
}

/// Builds (or finds) the targets on a Task thread.
///
/// # Errors
///
/// `RuntimeError` outside a running loop.
pub(super) fn start_build<F>(py: Python<'_>, body: F, cancel: Cancel) -> PyResult<PyTask>
where
  F: FnOnce(&Cancel) -> PyResult<Held> + Send + 'static,
{
  crate::anchor_workspace();

  start_thread(py, "targets", cancel, move |cancel| {
    let held = body(cancel)?;

    Ok(Box::new(move |py| {
      Ok(Py::new(py, PyTextTargets { inner: Arc::new(held) })?.into_any())
    }))
  })
}

/// Builds (or finds) the piece counts, on a worker thread, as a record.
///
/// # Errors
///
/// The errors `pieces` lists.
pub(super) fn pieces(
  py: Python<'_>,
  store: &Store,
  dataset: DatasetArg,
  tokenizer: &str,
  level: TextLevel,
  cancel: &Cancel,
) -> PyResult<Py<PyAny>> {
  let (store, tokenizer) = (store.clone(), tokenizer.to_owned());
  let watch = cancel.clone();

  crate::anchor_workspace();

  let record = run_cancellable(py, "pieces", cancel, std::convert::identity, move || -> PyResult<_> {
    let view = view_of(&store, &dataset, None)?;
    let texts = the::text::Texts::of_view(&view, level);

    let registry = Registry::find().map_err(super::to_py_model)?;
    let entry = registry.get(&tokenizer).map_err(super::to_py_model)?;
    let stored = the::text::pieces(&store, entry, &texts, level, &watch).map_err(to_py_text)?;
    let counts = stored.read().map_err(to_py_text)?;

    Ok(serde_json::json!({
      "key": stored.artifact.key().to_hex(),
      "outcome": outcome_name(stored.outcome),
      "counts": counts,
    }))
  })?;

  Ok(crate::convert::to_python(py, &record)?.unbind())
}
