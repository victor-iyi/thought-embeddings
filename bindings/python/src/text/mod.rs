//! `thought_embeddings.text`: text targets, piece counts, embeddings and token ids of a registry's models.
//!
//! Every call that reads or builds releases the interpreter and runs on a worker thread that stops on Ctrl-C or when
//! its `cancel=` fires; each has a `start_` form that returns a `Task`. A model opened once as an `Encoder` or a
//! `Tokenizer` serves many calls.

mod handles;
mod oneshot;
mod stored;
mod table;

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use the::store::{Store, StoreError as CoreStoreError};
use the::text::{TEXT_LEVELS, TextError as Error, level_name};
use the::verdict::artifacts::text::TextLevel;
use the::view::View;

pub(crate) use handles::{
  PyEncoder, PyTokenizer, open_encoder, open_tokenizer, start_open_encoder, start_open_tokenizer,
};
pub(crate) use oneshot::{encode, start_encode, start_tokenize, tokenize};
pub(crate) use stored::PyTextTargets;
pub(crate) use table::{PyPieceTable, piece_table, start_piece_table};

/// The names of the text levels the library lists, in its order.
pub(crate) const LEVEL_NAMES: [&str; TEXT_LEVELS.len()] = {
  let mut names = [""; TEXT_LEVELS.len()];
  let mut at = 0;

  while at < TEXT_LEVELS.len() {
    names[at] = level_name(TEXT_LEVELS[at]);
    at += 1;
  }

  names
};

use crate::cancel::{PyCancel, job_cancel};
use crate::compute::to_py_compute;
use crate::error::native_error;
use crate::models::to_py_model;
use crate::store::{PyStore, to_py};
use crate::task::PyTask;
use crate::verdict::to_py_verdict;
use crate::view::{PyView, parse, to_py_view};

native_error! {
  /// An error raised by the text layer.
  ///
  /// Raised for a model whose files are not in the store, a file that disagrees with its registry entry, a tokeniser
  /// that fails on a text, or a reference that does not match.
  ///
  /// Store, registry, device and scoring failures raise `StoreError`, `ModelError`, `ComputeError` and
  /// `VerdictError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     text.encode(store, ['a'], model='tiny-bert')
  ///     ... except thought_embeddings.text.TextError as error:
  ///     ...     print('the models fetch' in str(error))
  ///     True
  TextError in "thought_embeddings.text";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(TextError('not fetched'))
  ///     'not fetched'
  new;

  /// The text layer's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps a text error to its Python exception: the layers below keep their own classes.
pub(crate) fn to_py_text(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    Error::Hub(error) => to_py_model(error),
    Error::Verdict(error) => to_py_verdict(error),
    Error::Compute(error) => to_py_compute(error),
    Error::Cancelled => to_py(CoreStoreError::Cancelled),
    other => PyErr::new::<TextError, _>(other.to_string()),
  }
}

/// The text level a name stands for.
///
/// # Errors
///
/// `ValueError` naming the choices.
pub(crate) fn level_of(name: &str) -> PyResult<TextLevel> {
  parse("text level", name, &LEVEL_NAMES)
}

/// A dataset as a text call takes it: its id, or a `View` already open.
#[derive(FromPyObject)]
pub(crate) enum DatasetGiven<'py> {
  /// A dataset id, opened by the call.
  Id(String),
  /// A view, used as it is.
  View(Bound<'py, PyView>),
}

/// A dataset as a text call's worker reads it: an id to open, or a view already open.
pub(crate) enum DatasetArg {
  /// The dataset id.
  Id(String),
  /// The view.
  View(Arc<View>),
}

impl DatasetArg {
  /// The dataset a call was given, checked against its `tasks`: a view is never narrowed again.
  ///
  /// # Errors
  ///
  /// `ValueError` for a view given together with tasks.
  pub(crate) fn of(given: DatasetGiven<'_>, tasks: Option<&[String]>) -> PyResult<Self> {
    match given {
      DatasetGiven::View(_) if tasks.is_some() => Err(PyValueError::new_err(
        "tasks= narrows a dataset id; a View is used as it is: narrow the View instead",
      )),
      DatasetGiven::View(view) => Ok(Self::View(Arc::clone(&view.get().inner))),
      DatasetGiven::Id(id) => Ok(Self::Id(id)),
    }
  }
}

/// The view a text call reads: `dataset` opened in `store` and narrowed to `tasks`, or the view it is.
///
/// A view of another store is not checked against `store`.
///
/// # Errors
///
/// The view's errors when the dataset is not built or a task is not its own.
pub(crate) fn view_of(store: &Store, dataset: &DatasetArg, tasks: Option<&[String]>) -> PyResult<Arc<View>> {
  match dataset {
    DatasetArg::Id(id) => open_view(store, id, tasks).map(Arc::new),
    DatasetArg::View(view) => Ok(Arc::clone(view)),
  }
}

/// Which text of a dataset's units is embedded, as `targets` and `pieces` take it.
///
/// Opens `dataset` in `store`, narrowed to `tasks` when given.
///
/// # Errors
///
/// The view's errors when the dataset is not built or a task is not its own.
pub(crate) fn open_view(store: &the::store::Store, dataset: &str, tasks: Option<&[String]>) -> PyResult<View> {
  let view = View::open(store, dataset).map_err(to_py_view)?;

  match tasks {
    Some(tasks) => view
      .tasks(&tasks.iter().map(String::as_str).collect::<Vec<_>>())
      .map_err(to_py_view),
    None => Ok(view),
  }
}

/// Builds, or finds, the text targets of a dataset under one registry model.
///
/// One unit-length vector per text of the dataset at `level`, computed once on the CPU in `f32` whatever device a run
/// uses, and found in the store after: the key leaves the fold, the subject and the device out. The registry is found
/// from the working directory. `vectors` and `ids` are read-only views of the stored arrays, without a copy.
///
/// Args:
///     store: The store holding the dataset; the targets are written to it.
///     dataset: The dataset id, or a `View` of it, used as it is (a view of another store is not checked against
///         `store`, which the targets go to).
///     model: A registry model that embeds text, by name.
///     level: Which text of each unit: the `sentence` read, or a trial's class `label`.
///     tasks: Narrow a dataset id's view to these tasks; all of them when None. The targets cover the whole
///         dataset's texts either way, so every view of one dataset shares one set.
///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The targets: their `key`, `ids`, `vectors` and `card`.
///
/// Raises:
///     TextError: The model's files are not in the store (the message is the command that fetches them), or the
///         model embeds nothing.
///     ModelError: The model is not in the registry.
///     ViewError: The dataset is not built or a task is not its own.
///     ValueError: A `View` is given with `tasks`.
///     StoreError: The work was stopped.
///     KeyboardInterrupt: The work was interrupted; finished artifacts are kept.
///
/// Example:
///     >>> _native.text.targets(store, 'demo', model='tiny-bert').vectors.shape[1]
///     64
#[pyfunction]
#[pyo3(signature = (
  store,
  dataset,
  *,
  model,
  level: "typing.Literal['sentence', 'label']" = "sentence",
  tasks: "typing.Sequence[str] | None" = None,
  cancel = None,
) -> "TextTargets")]
pub(crate) fn targets(
  py: Python<'_>,
  store: &PyStore,
  dataset: DatasetGiven<'_>,
  model: &str,
  level: &str,
  tasks: Option<Vec<String>>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTextTargets> {
  let dataset = DatasetArg::of(dataset, tasks.as_deref())?;

  stored::build(
    py,
    stored::targeting(store.inner.clone(), dataset, model.to_owned(), level_of(level)?, tasks),
    &job_cancel(cancel.map(Bound::get)),
  )
}

/// Starts `targets` and returns its `Task` at once: the targets are built, or found, on a Task thread.
///
/// It takes `targets`'s arguments and its result is `targets`'s, from the running loop.
///
/// Args:
///     store: The store holding the dataset; the targets are written to it.
///     dataset: The dataset id, or a `View` of it, used as it is.
///     model: A registry model that embeds text, by name.
///     level: Which text of each unit: the `sentence` read, or a trial's class `label`.
///     tasks: Narrow a dataset id's view to these tasks; all of them when None.
///     cancel: Stops the work when fired.
///
/// Returns:
///     The Task, whose result is the `TextTargets`.
///
/// Raises:
///     ValueError: A `View` is given with `tasks`, or the level is not one this call knows.
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (
  store,
  dataset,
  *,
  model,
  level: "typing.Literal['sentence', 'label']" = "sentence",
  tasks: "typing.Sequence[str] | None" = None,
  cancel = None,
))]
pub(crate) fn start_targets(
  py: Python<'_>,
  store: &PyStore,
  dataset: DatasetGiven<'_>,
  model: &str,
  level: &str,
  tasks: Option<Vec<String>>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let dataset = DatasetArg::of(dataset, tasks.as_deref())?;

  stored::start_build(
    py,
    stored::targeting(store.inner.clone(), dataset, model.to_owned(), level_of(level)?, tasks),
    job_cancel(cancel.map(Bound::get)),
  )
}

/// The piece counts of a dataset's texts under a tokeniser: how many word pieces each word of each text becomes.
///
/// Built once and found in the store after. Any registry model with a `tokenizer.json` serves, a text encoder, a
/// static table or a tokeniser alone. `piece_table` gives the same counts as arrays.
///
/// Args:
///     store: The store holding the dataset.
///     dataset: The dataset id, or a `View` of it, used as it is.
///     tokenizer: A registry model whose tokeniser to use, by name.
///     level: Which text of each unit: the `sentence` read, or a trial's class `label`.
///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     A record: the artifact's `key`, whether it was `created` or a `hit`, and `counts`, each text's content id
///     (as text) mapped to the non-zero piece count of each word.
///
/// Raises:
///     TextError: The tokeniser's file is not in the store, or a text does not encode.
///     ModelError: The model is not in the registry.
///     StoreError: The work was stopped.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.text.pieces(store, 'demo', tokenizer='tiny-bert')['outcome']
///     'created'
#[pyfunction]
#[pyo3(signature = (
  store,
  dataset,
  *,
  tokenizer,
  level: "typing.Literal['sentence', 'label']" = "sentence",
  cancel = None,
) -> "dict[str, object]")]
pub(crate) fn pieces(
  py: Python<'_>,
  store: &PyStore,
  dataset: DatasetGiven<'_>,
  tokenizer: &str,
  level: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Py<PyAny>> {
  let dataset = DatasetArg::of(dataset, None)?;

  stored::pieces(
    py,
    &store.inner,
    dataset,
    tokenizer,
    level_of(level)?,
    &job_cancel(cancel.map(Bound::get)),
  )
}
