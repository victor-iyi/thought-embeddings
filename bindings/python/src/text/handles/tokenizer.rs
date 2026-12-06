//! [`PyTokenizer`] (`Tokenizer`): a registry model's tokeniser opened once.
//!
//! # Examples
//!
//! Shown in use by `tests/models/test_handles.py::test_a_tokenizer_gives_what_tokenize_gives`.

use std::sync::Arc;

use pyo3::prelude::*;
use the::text::TextTokenizer;

use super::vectors::delivered_ids;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::task::{PyTask, start_thread};
use crate::text::to_py_text;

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
  pub(super) inner: Arc<TextTokenizer>,
  /// The registry model's name.
  pub(super) name: String,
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
