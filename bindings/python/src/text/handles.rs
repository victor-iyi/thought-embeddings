//! `Encoder` and `Tokenizer`: a registry model opened once and held by the caller, serving many calls; and the
//! one-shot `encode` and `tokenize`, which open and serve in one job.

use std::convert::Infallible;
use std::sync::Arc;

use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use the::compute::{Compute, FloatKind};
use the::hub::Registry;
use the::store::{Cancel, Store};
use the::text::{TextEncoder, TextError as Error, TextTokenizer};

use super::to_py_text;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::compute::process_settings;
use crate::store::PyStore;
use crate::task::{Deliver, PyTask, start_thread};
use crate::view::{NdArray, array};

/// Vectors an encoder made, row-major, with their width.
pub(super) type Encoded = (Arc<Vec<f32>>, usize);

/// Opens a registry model as an encoder on a device, as `encode` and `open_encoder` do.
///
/// # Errors
///
/// The registry's, the device's and the model's errors, and [`Error::Cancelled`] when `cancel` fired before or
/// while the model loaded.
pub(super) fn open_text_encoder(
  store: &Store,
  model: &str,
  device: &str,
  cancel: &Cancel,
) -> Result<TextEncoder, Error> {
  cancel.check()?;

  let registry = Registry::find()?;
  let entry = registry.get(model)?;
  let settings = process_settings(Some(store))?;
  let compute = Compute::resolve(Some(device.parse()?), &settings)?;

  let encoder = TextEncoder::open(store, entry, &compute, FloatKind::F32)?;

  cancel.check()?;

  Ok(encoder)
}

/// Opens a registry model's tokeniser, as `tokenize` and `open_tokenizer` do.
///
/// # Errors
///
/// The registry's and the tokeniser's errors, and [`Error::Cancelled`] when `cancel` fired before or after.
pub(super) fn open_text_tokenizer(store: &Store, tokenizer: &str, cancel: &Cancel) -> Result<TextTokenizer, Error> {
  cancel.check()?;

  let registry = Registry::find()?;
  let entry = registry.get(tokenizer)?;
  let (tokenizer, ..) = the::text::targets::tokenizer_of(store, entry)?;

  cancel.check()?;

  Ok(tokenizer)
}

/// One vector per text, and the width: 0 for no text.
///
/// # Errors
///
/// [`Error::Tokenizer`] for a text that does not encode, and [`Error::Cancelled`] when `cancel` fires.
pub(super) fn encode_with(encoder: &TextEncoder, texts: &[String], cancel: &Cancel) -> Result<Encoded, Error> {
  let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
  let vectors = encoder.encode(&refs, cancel)?;
  let dim = if refs.is_empty() { 0 } else { vectors.len() / refs.len() };

  Ok((Arc::new(vectors), dim))
}

// The stubs name the vectors by the package's own alias, which names NumPy lazily: a module rendered from a stub then
// imports the alias, and importing the package never imports NumPy.
/// `thought_embeddings.text.Vectors`, in a type hint.
const VECTORS: PyStaticExpr = PyStaticExpr::Attribute {
  value: &PyStaticExpr::Name {
    id: "thought_embeddings.text",
  },
  attr: "Vectors",
};

/// The vectors an encoder made, as a read-only `float32` array typed `text.Vectors` in the stubs.
pub(crate) struct Vectors<'py>(NdArray<'py, f32>);

impl<'py> IntoPyObject<'py> for Vectors<'py> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = VECTORS;

  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    self.0.into_pyobject(py)
  }
}

/// The vectors as a read-only `(texts, dim)` array that owns them.
///
/// # Errors
///
/// Whatever `numpy.asarray` raises.
pub(super) fn vectors_of<'py>(py: Python<'py>, (vectors, dim): &Encoded) -> PyResult<Vectors<'py>> {
  array(py, vectors, |vectors| Ok(vectors.as_slice()), &[*dim]).map(Vectors)
}

/// The vectors handed to the loop as the array `encode` returns.
pub(super) fn delivered_vectors(encoded: Encoded) -> Deliver {
  Box::new(move |py| {
    let Ok(made) = vectors_of(py, &encoded)?.into_pyobject(py);

    Ok(made.unbind())
  })
}

/// The token ids handed to the loop as the lists `tokenize` returns.
pub(super) fn delivered_ids(ids: Vec<Vec<u32>>) -> Deliver {
  Box::new(move |py| Ok(ids.into_pyobject(py)?.unbind()))
}

/// A registry model opened once as a text encoder on a device: every `encode` on it reuses the loaded model.
///
/// Opened by `text.open_encoder`. The handle holds the model (on a GPU, its device memory) until it is dropped; it is
/// never shared through a cache, and a store that later loses the model's files does not affect it.
///
/// Example:
///     >>> encoder = text.open_encoder(store, 'tiny-bert')
///     >>> encoder.encode(['a cat', 'a dog']).shape
///     (2, 64)
#[pyclass(name = "Encoder", module = "thought_embeddings.text", frozen)]
pub(crate) struct PyEncoder {
  /// The loaded model.
  inner: Arc<TextEncoder>,
  /// The registry model's name.
  model: String,
  /// The device it runs on, as it was asked for.
  device: String,
}

#[pymethods]
impl PyEncoder {
  /// The registry model's name.
  #[getter]
  fn model(&self) -> &str {
    &self.model
  }

  /// The device the model runs on, as `open_encoder` was given it.
  #[getter]
  fn device(&self) -> &str {
    &self.device
  }

  /// The vectors' width.
  #[getter]
  fn dim(&self) -> usize {
    self.inner.dim()
  }

  /// Embeds texts with the held model: one unit-length `float32` vector per text, as `text.encode` gives them.
  ///
  /// Args:
  ///     texts: The texts to embed.
  ///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The vectors, `(len(texts), dim)`, read-only.
  ///
  /// Raises:
  ///     TextError: A text does not encode.
  ///     StoreError: The work was stopped.
  ///     KeyboardInterrupt: The work was interrupted.
  #[pyo3(signature = (texts: "typing.Sequence[str]", *, cancel = None))]
  fn encode<'py>(
    &self,
    py: Python<'py>,
    texts: Vec<String>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<Vectors<'py>> {
    let cancel = job_cancel(cancel.map(Bound::get));
    let (model, watch) = (Arc::clone(&self.inner), cancel.clone());

    let vectors = run_cancellable(py, "encode", &cancel, to_py_text, move || {
      encode_with(&model, &texts, &watch)
    })?;

    vectors_of(py, &vectors)
  }

  /// Starts `encode` and returns its `Task` at once: the texts are embedded on a Task thread.
  ///
  /// It takes `encode`'s arguments and its result is `encode`'s, from the running loop.
  ///
  /// Args:
  ///     texts: The texts to embed.
  ///     cancel: Stops the work when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the vectors.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (texts: "typing.Sequence[str]", *, cancel = None))]
  fn start_encode(&self, py: Python<'_>, texts: Vec<String>, cancel: Option<&Bound<'_, PyCancel>>) -> PyResult<PyTask> {
    let model = Arc::clone(&self.inner);

    start_thread(py, "encode", job_cancel(cancel.map(Bound::get)), move |cancel| {
      let vectors = encode_with(&model, &texts, cancel).map_err(to_py_text)?;

      Ok(delivered_vectors(vectors))
    })
  }

  /// The encoder as Python would spell it: the model, the device and the width.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "Encoder(model={:?}, device={:?}, dim={})",
      self.model,
      self.device,
      self.inner.dim()
    )
  }
}

/// A registry model's tokeniser opened once: every `tokenize` on it reuses it.
///
/// Opened by `text.open_tokenizer`. The handle holds the tokeniser until it is dropped; it is never shared through a
/// cache, and a store that later loses the file does not affect it.
///
/// Example:
///     >>> tokenizer = text.open_tokenizer(store, 'tiny-bert')
///     >>> tokenizer.tokenize(['a cat'])[0][0]
///     2
#[pyclass(name = "Tokenizer", module = "thought_embeddings.text", frozen)]
pub(crate) struct PyTokenizer {
  /// The loaded tokeniser.
  inner: Arc<TextTokenizer>,
  /// The registry model's name.
  name: String,
}

#[pymethods]
impl PyTokenizer {
  /// The registry model's name.
  #[getter]
  fn name(&self) -> &str {
    &self.name
  }

  /// The token ids of texts under the held tokeniser, as `text.tokenize` gives them.
  ///
  /// Args:
  ///     texts: The texts to tokenise.
  ///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     One list of ids per text, with the special tokens and the truncation the model's entry sets.
  ///
  /// Raises:
  ///     TextError: A text does not encode.
  ///     StoreError: The work was stopped.
  ///     KeyboardInterrupt: The work was interrupted.
  #[pyo3(signature = (texts: "typing.Sequence[str]", *, cancel = None) -> "list[list[int]]")]
  fn tokenize(
    &self,
    py: Python<'_>,
    texts: Vec<String>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<Vec<Vec<u32>>> {
    let cancel = job_cancel(cancel.map(Bound::get));
    let (tokenizer, watch) = (Arc::clone(&self.inner), cancel.clone());

    run_cancellable(py, "tokenize", &cancel, to_py_text, move || {
      tokenizer.encode_all("", &texts, &watch)
    })
  }

  /// Starts `tokenize` and returns its `Task` at once: the texts are tokenised on a Task thread.
  ///
  /// It takes `tokenize`'s arguments and its result is `tokenize`'s, from the running loop.
  ///
  /// Args:
  ///     texts: The texts to tokenise.
  ///     cancel: Stops the work when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the lists of ids.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (texts: "typing.Sequence[str]", *, cancel = None))]
  fn start_tokenize(
    &self,
    py: Python<'_>,
    texts: Vec<String>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let tokenizer = Arc::clone(&self.inner);

    start_thread(py, "tokenize", job_cancel(cancel.map(Bound::get)), move |cancel| {
      let ids = tokenizer.encode_all("", &texts, cancel).map_err(to_py_text)?;

      Ok(delivered_ids(ids))
    })
  }

  /// The tokeniser as Python would spell it: the model's name.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!("Tokenizer(name={:?})", self.name)
  }
}

/// The body of `open_encoder` and `start_open_encoder`.
fn opening_encoder(
  store: Store,
  model: String,
  device: String,
) -> impl FnOnce(&Cancel) -> PyResult<PyEncoder> + Send + 'static {
  move |cancel: &Cancel| {
    let encoder = open_text_encoder(&store, &model, &device, cancel).map_err(to_py_text)?;

    Ok(PyEncoder {
      inner: Arc::new(encoder),
      model,
      device,
    })
  }
}

/// The body of `open_tokenizer` and `start_open_tokenizer`.
fn opening_tokenizer(store: Store, name: String) -> impl FnOnce(&Cancel) -> PyResult<PyTokenizer> + Send + 'static {
  move |cancel: &Cancel| {
    let tokenizer = open_text_tokenizer(&store, &name, cancel).map_err(to_py_text)?;

    Ok(PyTokenizer {
      inner: Arc::new(tokenizer),
      name,
    })
  }
}

/// Opens a registry model once as a text encoder on a device, for many `encode` calls.
///
/// The model is found in the registry (from the working directory), its files read from the store and loaded on the
/// device, once. The `Encoder` holds the model, on a GPU its device memory, until it is dropped; every `encode` on it
/// gives exactly what `text.encode` gives.
///
/// Args:
///     store: The store holding the model's files.
///     model: A registry model that embeds text, by name.
///     device: The device to run on, as `compute.resolve` takes it.
///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The encoder.
///
/// Raises:
///     TextError: The model's files are not in the store, or the model embeds nothing.
///     ModelError: The model is not in the registry.
///     ComputeError: The device name does not parse or the device is not available.
///     StoreError: The work was stopped.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.text.open_encoder(store, 'tiny-bert').dim
///     64
#[pyfunction]
#[pyo3(signature = (store, model, *, device = "flex", cancel = None) -> "Encoder")]
pub(crate) fn open_encoder(
  py: Python<'_>,
  store: &PyStore,
  model: &str,
  device: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyEncoder> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (
    opening_encoder(store.inner.clone(), model.to_owned(), device.to_owned()),
    cancel.clone(),
  );

  crate::anchor_workspace();

  run_cancellable(py, "open-encoder", &cancel, std::convert::identity, move || {
    body(&watch)
  })
}

/// Starts `open_encoder` and returns its `Task` at once: the model is loaded on a Task thread.
///
/// It takes `open_encoder`'s arguments and its result is `open_encoder`'s, from the running loop.
///
/// Args:
///     store: The store holding the model's files.
///     model: A registry model that embeds text, by name.
///     device: The device to run on, as `compute.resolve` takes it.
///     cancel: Stops the work when fired.
///
/// Returns:
///     The Task, whose result is the `Encoder`.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, model, *, device = "flex", cancel = None))]
pub(crate) fn start_open_encoder(
  py: Python<'_>,
  store: &PyStore,
  model: &str,
  device: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = opening_encoder(store.inner.clone(), model.to_owned(), device.to_owned());

  crate::anchor_workspace();

  start_thread(py, "open-encoder", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let encoder = body(cancel)?;

    Ok(Box::new(move |py| Ok(Py::new(py, encoder)?.into_any())))
  })
}

/// Opens a registry model's tokeniser once, for many `tokenize` calls.
///
/// The `Tokenizer` holds it until it is dropped; every `tokenize` on it gives exactly what `text.tokenize` gives.
///
/// Args:
///     store: The store holding the tokeniser's file.
///     tokenizer: A registry model whose tokeniser to use, by name.
///     cancel: Stops the work when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The tokeniser.
///
/// Raises:
///     TextError: The tokeniser's file is not in the store.
///     ModelError: The model is not in the registry.
///     StoreError: The work was stopped.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.text.open_tokenizer(store, 'tiny-bert').name
///     'tiny-bert'
#[pyfunction]
#[pyo3(signature = (store, tokenizer, *, cancel = None) -> "Tokenizer")]
pub(crate) fn open_tokenizer(
  py: Python<'_>,
  store: &PyStore,
  tokenizer: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTokenizer> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (
    opening_tokenizer(store.inner.clone(), tokenizer.to_owned()),
    cancel.clone(),
  );

  crate::anchor_workspace();

  run_cancellable(py, "open-tokenizer", &cancel, std::convert::identity, move || {
    body(&watch)
  })
}

/// Starts `open_tokenizer` and returns its `Task` at once: the tokeniser is read on a Task thread.
///
/// It takes `open_tokenizer`'s arguments and its result is `open_tokenizer`'s, from the running loop.
///
/// Args:
///     store: The store holding the tokeniser's file.
///     tokenizer: A registry model whose tokeniser to use, by name.
///     cancel: Stops the work when fired.
///
/// Returns:
///     The Task, whose result is the `Tokenizer`.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, tokenizer, *, cancel = None))]
pub(crate) fn start_open_tokenizer(
  py: Python<'_>,
  store: &PyStore,
  tokenizer: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = opening_tokenizer(store.inner.clone(), tokenizer.to_owned());

  crate::anchor_workspace();

  start_thread(
    py,
    "open-tokenizer",
    job_cancel(cancel.map(Bound::get)),
    move |cancel| {
      let tokenizer = body(cancel)?;

      Ok(Box::new(move |py| Ok(Py::new(py, tokenizer)?.into_any())))
    },
  )
}
