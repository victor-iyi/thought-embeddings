//! [`PyEncoder`] (`Encoder`): a registry model opened once as a text encoder.
//!
//! # Examples
//!
//! Shown in use by `tests/models/test_handles.py::test_an_encoder_gives_what_encode_gives`.

use std::sync::Arc;

use pyo3::prelude::*;
use the::compute::DeviceSpec;
use the::text::TextEncoder;

use super::open::encode_with;
use super::vectors::{Vectors, delivered_vectors, vectors_of};
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::task::{PyTask, start_thread};
use crate::text::to_py_text;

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
  pub(super) inner: Arc<TextEncoder>,
  /// The registry model's name.
  pub(super) model: String,
  /// The device it runs on, as it was asked for.
  pub(super) device: DeviceSpec,
}

#[pymethods]
impl PyEncoder {
  /// The registry model's name.
  #[getter]
  fn model(&self) -> &str {
    &self.model
  }

  /// The device the model runs on, as `open_encoder` was given it: `auto`, or a backend and an index (`flex:0`).
  ///
  /// Example:
  ///     >>> text.open_encoder(store, 'tiny-bert', device='flex').device
  ///     'flex:0'
  #[getter]
  fn device(&self) -> String {
    self.device.to_string()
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
      self.device.to_string(),
      self.inner.dim()
    )
  }
}
