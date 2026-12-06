//! The one-shot `encode` and `tokenize`: a registry model opened and served in one job, as the handles serve it.

use pyo3::prelude::*;
use the::compute::DeviceSpec;
use the::store::{Cancel, Store};
use the::text::TextError as Error;

use super::handles::{
  Encoded, Vectors, delivered_ids, delivered_vectors, encode_with, open_text_encoder, open_text_tokenizer, vectors_of,
};
use super::to_py_text;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::compute::DeviceName;
use crate::store::PyStore;
use crate::task::{PyTask, start_thread};

/// The body of `encode` and `start_encode`: the model opened and the texts embedded in one job.
fn encoding(
  store: Store,
  texts: Vec<String>,
  model: String,
  device: DeviceSpec,
) -> impl FnOnce(&Cancel) -> Result<Encoded, Error> + Send + 'static {
  move |cancel: &Cancel| {
    let encoder = open_text_encoder(&store, &model, device, cancel)?;

    encode_with(&encoder, &texts, cancel)
  }
}

/// The body of `tokenize` and `start_tokenize`: the tokeniser opened and the texts tokenised in one job.
fn tokenizing(
  store: Store,
  texts: Vec<String>,
  tokenizer: String,
) -> impl FnOnce(&Cancel) -> Result<Vec<Vec<u32>>, Error> + Send + 'static {
  move |cancel: &Cancel| {
    let tokenizer = open_text_tokenizer(&store, &tokenizer, cancel)?;

    tokenizer.encode_all("", &texts, cancel)
  }
}

/// Embeds texts with a registry model: one unit-length `float32` vector per text.
///
/// Texts are prefixed as the registry entry says, tokenised, truncated, batched by length, pooled and normalised. The
/// model is opened for this call alone; `open_encoder` opens it once for many calls.
///
/// Args:
///     store: The store holding the model's files.
///     texts: The texts to embed.
///     model: A registry model that embeds text, by name.
///     device: The device to run on, as `compute.resolve` takes it.
///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The vectors, `(len(texts), dim)`, read-only.
///
/// Raises:
///     TextError: The model's files are not in the store, or a text does not encode.
///     ComputeError: The device name does not parse or the device is not available.
///     StoreError: The work was stopped.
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
  device = DeviceName::FLEX,
  cancel = None,
))]
pub(crate) fn encode<'py>(
  py: Python<'py>,
  store: &PyStore,
  texts: Vec<String>,
  model: &str,
  device: DeviceName,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Vectors<'py>> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (
    encoding(store.inner.clone(), texts, model.to_owned(), device.0),
    cancel.clone(),
  );

  crate::anchor_workspace();

  let encoded = run_cancellable(py, "encode", &cancel, to_py_text, move || body(&watch))?;

  vectors_of(py, &encoded)
}

/// Starts `encode` and returns its `Task` at once: the model is opened and the texts embedded on a Task thread.
///
/// It takes `encode`'s arguments and its result is `encode`'s, from the running loop.
///
/// Args:
///     store: The store holding the model's files.
///     texts: The texts to embed.
///     model: A registry model that embeds text, by name.
///     device: The device to run on, as `compute.resolve` takes it.
///     cancel: Stops the work when fired.
///
/// Returns:
///     The Task, whose result is the vectors.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, texts: "typing.Sequence[str]", *, model, device = DeviceName::FLEX, cancel = None))]
pub(crate) fn start_encode(
  py: Python<'_>,
  store: &PyStore,
  texts: Vec<String>,
  model: &str,
  device: DeviceName,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = encoding(store.inner.clone(), texts, model.to_owned(), device.0);

  crate::anchor_workspace();

  start_thread(py, "encode", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let encoded = body(cancel).map_err(to_py_text)?;

    Ok(delivered_vectors(encoded))
  })
}

/// The token ids of texts under a registry model's tokeniser.
///
/// The tokeniser is opened for this call alone; `open_tokenizer` opens it once for many calls.
///
/// Args:
///     store: The store holding the tokeniser's file.
///     texts: The texts to tokenise.
///     tokenizer: A registry model whose tokeniser to use, by name.
///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     One list of ids per text, with the special tokens and the truncation the model's entry sets.
///
/// Raises:
///     TextError: The tokeniser's file is not in the store, or a text does not encode.
///     ModelError: The model is not in the registry.
///     StoreError: The work was stopped.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.text.tokenize(store, ['a cat'], tokenizer='tiny-bert')[0][0]
///     2
#[pyfunction]
#[pyo3(signature = (store, texts: "typing.Sequence[str]", *, tokenizer, cancel = None) -> "list[list[int]]")]
pub(crate) fn tokenize(
  py: Python<'_>,
  store: &PyStore,
  texts: Vec<String>,
  tokenizer: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Vec<Vec<u32>>> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (
    tokenizing(store.inner.clone(), texts, tokenizer.to_owned()),
    cancel.clone(),
  );

  crate::anchor_workspace();

  run_cancellable(py, "tokenize", &cancel, to_py_text, move || body(&watch))
}

/// Starts `tokenize` and returns its `Task` at once: the tokeniser opened and the texts tokenised on a Task thread.
///
/// It takes `tokenize`'s arguments and its result is `tokenize`'s, from the running loop.
///
/// Args:
///     store: The store holding the tokeniser's file.
///     texts: The texts to tokenise.
///     tokenizer: A registry model whose tokeniser to use, by name.
///     cancel: Stops the work when fired.
///
/// Returns:
///     The Task, whose result is the lists of ids.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, texts: "typing.Sequence[str]", *, tokenizer, cancel = None))]
pub(crate) fn start_tokenize(
  py: Python<'_>,
  store: &PyStore,
  texts: Vec<String>,
  tokenizer: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = tokenizing(store.inner.clone(), texts, tokenizer.to_owned());

  crate::anchor_workspace();

  start_thread(py, "tokenize", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let ids = body(cancel).map_err(to_py_text)?;

    Ok(delivered_ids(ids))
  })
}
