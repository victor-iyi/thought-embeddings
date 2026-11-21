//! `PieceTable`: a `text.pieces` artifact's counts as three read-only arrays, the ids over the stored file.

use std::sync::Arc;

use pyo3::prelude::*;
use the::hub::Registry;
use the::store::{Cancel, Key, Npy, Store};
use the::verdict::VerdictError;
use the::verdict::artifacts::text::{PieceFiles, TextLevel, open_pieces};

use super::stored::outcome_name;
use super::{DatasetArg, DatasetGiven, TextError, level_of, to_py_text, view_of};
use crate::arrays::{Uint16Array, bytes_as};
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::store::{PyStore, to_py};
use crate::task::{PyTask, start_thread};
use crate::view::{NdArray, array};

/// What a `piece_table` holds: the artifact, its ids mapped, and each text's counts laid end to end.
pub(crate) struct PieceHeld {
  /// The artifact's key.
  key: Key,
  /// Whether it was made now or found.
  outcome: &'static str,
  /// The content ids, one per text, rising.
  ids: Npy,
  /// Where each text's counts start in `counts`, and one past the last: one more than the ids.
  offsets: Vec<u64>,
  /// The non-zero counts of every text, in word order, as `u16` in the host's byte order.
  counts: Vec<u8>,
}

/// The piece counts of one dataset's texts under one tokeniser, as three read-only arrays.
///
/// Text `i` has id `ids[i]`, and its words' counts are `counts[offsets[i]:offsets[i + 1]]`. `ids` is a view of the
/// stored file, without a copy; `text.PieceCounts` reads the table as a mapping.
///
/// Example:
///     >>> table = text.piece_table(store, 'demo', tokenizer='tiny-bert')
///     >>> len(table.offsets) == len(table.ids) + 1
///     True
#[pyclass(name = "PieceTable", module = "thought_embeddings.text", frozen)]
pub(crate) struct PyPieceTable {
  /// The table.
  inner: Arc<PieceHeld>,
}

#[pymethods]
impl PyPieceTable {
  /// The `text.pieces` artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key.to_hex()
  }

  /// Whether the counts were `created` now or found (`hit`, or `fetched` from the remote tier).
  #[getter]
  fn outcome(&self) -> &'static str {
    self.inner.outcome
  }

  /// The content id of each text, rising.
  ///
  /// Returns:
  ///     The ids, `uint64`, read-only, over the stored file.
  #[getter]
  fn ids<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u64>> {
    array(py, &self.inner, |held| held.ids.as_slice::<u64>().map_err(to_py), &[])
  }

  /// Where each text's counts start in `counts`, with one past the last at the end.
  ///
  /// Returns:
  ///     The offsets, `uint64`, `len(ids) + 1` of them, read-only.
  #[getter]
  fn offsets<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u64>> {
    array(py, &self.inner, |held| Ok(held.offsets.as_slice()), &[])
  }

  /// The non-zero piece count of each word of each text, the texts laid end to end in the order of `ids`.
  ///
  /// Returns:
  ///     The counts, `uint16`, read-only.
  #[getter]
  fn counts<'py>(&self, py: Python<'py>) -> PyResult<Uint16Array<'py>> {
    let words = self.inner.counts.len() / 2;

    bytes_as(py, &self.inner, |held| Ok(held.counts.as_slice()), "uint16", &[words]).map(Uint16Array)
  }

  /// The number of texts.
  fn __len__(&self) -> usize {
    self.inner.ids.len()
  }

  /// The table as Python would spell a constructor call: the key, the texts and the words.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "PieceTable(key={:?}, texts={}, words={})",
      &self.inner.key.to_hex()[..8],
      self.inner.ids.len(),
      self.inner.counts.len() / 2
    )
  }
}

/// A failure to open the stored table: the store's keeps its class, and a table the layout refuses is the text
/// layer's.
fn to_py_table(error: VerdictError) -> PyErr {
  match error {
    VerdictError::Store(error) => to_py(error),
    other => PyErr::new::<TextError, _>(other.to_string()),
  }
}

/// The table of a stored `text.pieces` artifact: the ids mapped, the counts of each row gathered in one pass.
///
/// # Errors
///
/// `StoreError` when a file is missing or of another dtype, and `TextError` when the table is not one row of a width
/// above 0 per id, or the ids are 0 or not rising.
fn read_table(stored: &the::text::StoredPieces) -> PyResult<PieceHeld> {
  let PieceFiles { ids, table, width } = open_pieces(&stored.artifact).map_err(to_py_table)?;
  let values = table.as_slice::<u16>().map_err(to_py)?;

  // One pass in row order: each row's offset is where the rows before it ended.
  let mut offsets = Vec::with_capacity(ids.len() + 1);
  let mut counts = Vec::with_capacity(values.len() * 2);

  offsets.push(0);

  for row in values.chunks_exact(width) {
    for &count in row.iter().filter(|&&count| count > 0) {
      counts.extend_from_slice(&count.to_ne_bytes());
    }

    offsets.push((counts.len() / 2) as u64);
  }

  Ok(PieceHeld {
    key: stored.artifact.key(),
    outcome: outcome_name(stored.outcome),
    ids,
    offsets,
    counts,
  })
}

/// The body of `piece_table` and `start_piece_table`: the view found, the counts built or found, the table read.
fn tabling(
  store: Store,
  dataset: DatasetArg,
  tokenizer: String,
  level: TextLevel,
) -> impl FnOnce(&Cancel) -> PyResult<PyPieceTable> + Send + 'static {
  move |cancel: &Cancel| {
    let view = view_of(&store, &dataset, None)?;
    let texts = the::text::Texts::of_view(&view, level);

    let registry = Registry::find().map_err(super::to_py_model)?;
    let entry = registry.get(&tokenizer).map_err(super::to_py_model)?;
    let stored = the::text::pieces(&store, entry, &texts, level, cancel).map_err(to_py_text)?;

    Ok(PyPieceTable {
      inner: Arc::new(read_table(&stored)?),
    })
  }
}

/// The piece counts of a dataset's texts under a tokeniser, as three read-only arrays.
///
/// The counts `pieces` gives, built once and found in the store after: `ids` over the stored file, `offsets` and
/// `counts` made in one pass over the stored table.
///
/// Args:
///     store: The store holding the dataset.
///     dataset: The dataset id, or a `View` of it, used as it is (a view of another store is not checked against
///         `store`, which the counts go to).
///     tokenizer: A registry model whose tokeniser to use, by name.
///     level: Which text of each unit: the `sentence` read, or a trial's class `label`.
///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The table: its `key`, `outcome`, `ids`, `offsets` and `counts`.
///
/// Raises:
///     TextError: The tokeniser's file is not in the store, a text does not encode, or the stored table is malformed.
///     ModelError: The model is not in the registry.
///     StoreError: The work was stopped.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.text.piece_table(store, 'demo', tokenizer='tiny-bert').counts.dtype
///     dtype('uint16')
#[pyfunction]
#[pyo3(signature = (
  store,
  dataset,
  *,
  tokenizer,
  level: "typing.Literal['sentence', 'label']" = "sentence",
  cancel = None,
) -> "PieceTable")]
pub(crate) fn piece_table(
  py: Python<'_>,
  store: &PyStore,
  dataset: DatasetGiven<'_>,
  tokenizer: &str,
  level: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyPieceTable> {
  let dataset = DatasetArg::of(dataset, None)?;
  let body = tabling(store.inner.clone(), dataset, tokenizer.to_owned(), level_of(level)?);
  let cancel = job_cancel(cancel.map(Bound::get));
  let watch = cancel.clone();

  crate::anchor_workspace();

  run_cancellable(py, "pieces", &cancel, std::convert::identity, move || body(&watch))
}

/// Starts `piece_table` and returns its `Task` at once: the counts are built, or found, on a Task thread.
///
/// It takes `piece_table`'s arguments and its result is `piece_table`'s, from the running loop.
///
/// Args:
///     store: The store holding the dataset.
///     dataset: The dataset id, or a `View` of it, used as it is.
///     tokenizer: A registry model whose tokeniser to use, by name.
///     level: Which text of each unit: the `sentence` read, or a trial's class `label`.
///     cancel: Stops the work when fired.
///
/// Returns:
///     The Task, whose result is the `PieceTable`.
///
/// Raises:
///     ValueError: The level is not one this call knows.
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (
  store,
  dataset,
  *,
  tokenizer,
  level: "typing.Literal['sentence', 'label']" = "sentence",
  cancel = None,
))]
pub(crate) fn start_piece_table(
  py: Python<'_>,
  store: &PyStore,
  dataset: DatasetGiven<'_>,
  tokenizer: &str,
  level: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let dataset = DatasetArg::of(dataset, None)?;
  let body = tabling(store.inner.clone(), dataset, tokenizer.to_owned(), level_of(level)?);

  crate::anchor_workspace();

  start_thread(py, "pieces", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let table = body(cancel)?;

    Ok(Box::new(move |py| Ok(Py::new(py, table)?.into_any())))
  })
}
