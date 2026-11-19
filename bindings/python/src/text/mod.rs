//! `thought_embeddings.text`: text targets, piece counts, embeddings and token ids of a registry's models.
//!
//! Every call that reads or builds releases the interpreter and runs on a worker thread that stops on Ctrl-C.

mod stored;

use pyo3::prelude::*;
use the::compute::{Compute, FloatKind};
use the::hub::Registry;
use the::store::{Cancel, StoreError as CoreStoreError};
use the::text::{TEXT_LEVELS, TextEncoder, TextError as Error, Texts, level_name};
use the::verdict::artifacts::text::TextLevel;
use the::view::View;

pub(crate) use stored::PyTextTargets;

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

use crate::cancel::run_cancellable;
use crate::compute::{process_settings, to_py_compute};
use crate::error::native_error;
use crate::models::to_py_model;
use crate::store::{PyStore, to_py};
use crate::verdict::to_py_verdict;
use crate::view::{NdArray, array, parse, to_py_view};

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
///     dataset: The dataset id.
///     model: A registry model that embeds text, by name.
///     level: Which text of each unit: the `sentence` read, or a trial's class `label`.
///     tasks: Narrow the view to these tasks; all of them when None. The targets cover the whole dataset's texts
///         either way, so every view of one dataset shares one set.
///
/// Returns:
///     The targets: their `key`, `ids`, `vectors` and `card`.
///
/// Raises:
///     TextError: The model's files are not in the store (the message is the command that fetches them), or the
///         model embeds nothing.
///     ModelError: The model is not in the registry.
///     ViewError: The dataset is not built or a task is not its own.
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
) -> "TextTargets")]
pub(crate) fn targets(
  py: Python<'_>,
  store: &PyStore,
  dataset: &str,
  model: &str,
  level: &str,
  tasks: Option<Vec<String>>,
) -> PyResult<PyTextTargets> {
  stored::build(py, &store.inner, dataset, model, level_of(level)?, tasks)
}

/// The piece counts of a dataset's texts under a tokeniser: how many word pieces each word of each text becomes.
///
/// Built once and found in the store after. Any registry model with a `tokenizer.json` serves, a text encoder, a
/// static table or a tokeniser alone.
///
/// Args:
///     store: The store holding the dataset.
///     dataset: The dataset id.
///     tokenizer: A registry model whose tokeniser to use, by name.
///     level: Which text of each unit: the `sentence` read, or a trial's class `label`.
///
/// Returns:
///     A record: the artifact's `key`, whether it was `created` or a `hit`, and `counts`, each text's content id
///     (as text) mapped to the non-zero piece count of each word.
///
/// Raises:
///     TextError: The tokeniser's file is not in the store, or a text does not encode.
///     ModelError: The model is not in the registry.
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
) -> "dict[str, object]")]
pub(crate) fn pieces(
  py: Python<'_>,
  store: &PyStore,
  dataset: &str,
  tokenizer: &str,
  level: &str,
) -> PyResult<Py<PyAny>> {
  stored::pieces(py, &store.inner, dataset, tokenizer, level_of(level)?)
}

/// Embeds texts with a registry model: one unit-length `float32` vector per text.
///
/// Texts are prefixed as the registry entry says, tokenised, truncated, batched by length, pooled and normalised.
///
/// Args:
///     store: The store holding the model's files.
///     texts: The texts to embed.
///     model: A registry model that embeds text, by name.
///     device: The device to run on, as `compute.resolve` takes it.
///
/// Returns:
///     The vectors, `(len(texts), dim)`, read-only.
///
/// Raises:
///     TextError: The model's files are not in the store, or a text does not encode.
///     ComputeError: The device name does not parse or the device is not available.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.text.encode(store, ['a cat', 'a dog'], model='tiny-bert').shape
///     (2, 64)
#[pyfunction]
#[pyo3(signature = (
  store,
  texts: "typing.Sequence[str]",
  *,
  model,
  device = "flex",
) -> "numpy.typing.NDArray[numpy.float32]")]
pub(crate) fn encode<'py>(
  py: Python<'py>,
  store: &PyStore,
  texts: Vec<String>,
  model: &str,
  device: &str,
) -> PyResult<NdArray<'py, f32>> {
  let (store, model, device) = (store.inner.clone(), model.to_owned(), device.to_owned());
  let cancel = Cancel::new();
  let watch = cancel.clone();

  crate::anchor_workspace();

  let (vectors, dim) = run_cancellable(py, "encode", &cancel, to_py_text, move || -> Result<_, Error> {
    let registry = Registry::find()?;
    let entry = registry.get(&model)?;
    let settings = process_settings(Some(&store))?;
    let compute = Compute::resolve(Some(&device), &settings)?;

    let encoder = TextEncoder::open(&store, entry, &compute, FloatKind::F32)?;
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let vectors = encoder.encode(&refs, &watch)?;
    let dim = if refs.is_empty() { 0 } else { vectors.len() / refs.len() };

    Ok((std::sync::Arc::new(vectors), dim))
  })?;

  array(py, &vectors, |vectors| Ok(vectors.as_slice()), &[dim])
}

/// The token ids of texts under a registry model's tokeniser.
///
/// Args:
///     store: The store holding the tokeniser's file.
///     texts: The texts to tokenise.
///     tokenizer: A registry model whose tokeniser to use, by name.
///
/// Returns:
///     One list of ids per text, with the special tokens and the truncation the model's entry sets.
///
/// Raises:
///     TextError: The tokeniser's file is not in the store, or a text does not encode.
///     ModelError: The model is not in the registry.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.text.tokenize(store, ['a cat'], tokenizer='tiny-bert')[0][0]
///     2
#[pyfunction]
#[pyo3(signature = (store, texts: "typing.Sequence[str]", *, tokenizer) -> "list[list[int]]")]
pub(crate) fn tokenize(
  py: Python<'_>,
  store: &PyStore,
  texts: Vec<String>,
  tokenizer: &str,
) -> PyResult<Vec<Vec<u32>>> {
  let (store, tokenizer) = (store.inner.clone(), tokenizer.to_owned());
  let cancel = Cancel::new();
  let watch = cancel.clone();

  crate::anchor_workspace();

  run_cancellable(py, "tokenize", &cancel, to_py_text, move || -> Result<_, Error> {
    let registry = Registry::find()?;
    let entry = registry.get(&tokenizer)?;
    let (tokenizer, ..) = the::text::targets::tokenizer_of(&store, entry)?;

    tokenizer.encode_all("", &texts, &watch)
  })
}

/// Text artifacts' dataset texts at a level: shared by the targets and the pieces.
///
/// # Errors
///
/// The view's errors.
pub(crate) fn texts_of(store: &the::store::Store, dataset: &str, level: TextLevel) -> PyResult<Texts> {
  let view = open_view(store, dataset, None)?;

  Ok(Texts::of_view(&view, level))
}
