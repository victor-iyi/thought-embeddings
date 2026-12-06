//! `open_encoder`, `open_tokenizer` and their `start_` twins.
//!
//! # Examples
//!
//! Shown in use by `tests/models/test_handles.py::test_a_fired_cancel_stops_open_encoder`.

use std::sync::Arc;

use pyo3::prelude::*;
use the::compute::DeviceSpec;
use the::store::{Cancel, Store};

use super::encoder::PyEncoder;
use super::open::{open_text_encoder, open_text_tokenizer};
use super::tokenizer::PyTokenizer;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::compute::DeviceName;
use crate::store::PyStore;
use crate::task::{PyTask, start_thread};
use crate::text::to_py_text;

/// The body of `open_encoder` and `start_open_encoder`.
fn opening_encoder(
  store: Store,
  model: String,
  device: DeviceSpec,
) -> impl FnOnce(&Cancel) -> PyResult<PyEncoder> + Send + 'static {
  move |cancel: &Cancel| {
    let encoder = open_text_encoder(&store, &model, device, cancel).map_err(to_py_text)?;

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
#[pyo3(signature = (store, model, *, device = DeviceName::FLEX, cancel = None))]
pub(crate) fn open_encoder(
  py: Python<'_>,
  store: &PyStore,
  model: &str,
  device: DeviceName,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyEncoder> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (
    opening_encoder(store.inner.clone(), model.to_owned(), device.0),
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
#[pyo3(signature = (store, model, *, device = DeviceName::FLEX, cancel = None))]
pub(crate) fn start_open_encoder(
  py: Python<'_>,
  store: &PyStore,
  model: &str,
  device: DeviceName,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = opening_encoder(store.inner.clone(), model.to_owned(), device.0);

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
