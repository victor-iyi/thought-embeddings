//! `_native.view.PackAhead`: the thread that packs a pass's steps while the loop uses the one before.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use the::store::Cancel;
use the::view::{Ahead, Batch, Frame, Next, RING, ViewError};

use super::batch::PyBatch;
use super::fitted::PyFitted;
use super::frame::{PyFrame, rows_of};
use super::to_py_view;
use crate::cancel::POLL;

/// Packs the steps of one pass ahead of the loop, into the ring of one [`PyBatch`].
///
/// Not in `thought_embeddings.view`: `Batches` starts one for each pass with a `prefetch` of 1 or more. The thread owns
/// `Arc`s only and never attaches to the interpreter.
#[pyclass(name = "PackAhead", module = "thought_embeddings._native.view", frozen)]
pub(crate) struct PyPackAhead {
  /// The engine and its thread.
  engine: Mutex<Ahead<Batch, ViewError>>,
  /// The batch every step is shown through.
  batch: Py<PyBatch>,
}

impl PyPackAhead {
  /// The engine, locked.
  fn engine(&self) -> MutexGuard<'_, Ahead<Batch, ViewError>> {
    self.engine.lock().unwrap_or_else(PoisonError::into_inner)
  }
}

#[pymethods]
impl PyPackAhead {
  /// Starts packing `order` in steps of `size` into `batch`, up to `prefetch` steps ahead of the one shown.
  ///
  /// Args:
  ///     frame: The frame the rows belong to.
  ///     order: The rows to walk, as rows of the epochs table, in the order wanted.
  ///     size: Epochs per step.
  ///     drop_last: Leave out a final step shorter than `size`.
  ///     fit: A fit made in `frame`, or None.
  ///     batch: The batch every step is shown through; its buffers are refilled only while nothing holds them.
  ///     prefetch: How many steps may be packed or queued ahead, 1 or 2.
  ///
  /// Raises:
  ///     ValueError: `size` is 0 or `prefetch` is not 1 or 2.
  ///     RuntimeError: The thread cannot be started.
  #[new]
  #[pyo3(signature = (frame, order, size, drop_last, fit, batch, prefetch))]
  #[expect(
    clippy::too_many_arguments,
    reason = "one parameter per field of a pass: the frame, its steps and its ring"
  )]
  fn new(
    py: Python<'_>,
    frame: &PyFrame,
    order: &Bound<'_, PyAny>,
    size: usize,
    drop_last: bool,
    fit: Option<&PyFitted>,
    batch: Py<PyBatch>,
    prefetch: usize,
  ) -> PyResult<Self> {
    if size == 0 {
      return Err(PyValueError::new_err("size must be at least 1, not 0"));
    }

    if !(1..RING).contains(&prefetch) {
      return Err(PyValueError::new_err(format!(
        "prefetch must be 0, or from 1 to {}, not {prefetch}",
        RING - 1
      )));
    }

    let rows = rows_of(py, order)?;
    let (whole, rest) = (rows.len() / size, rows.len() % size);
    let steps = whole + usize::from(rest > 0 && !drop_last);

    let cancel = Cancel::new();
    let frame = Frame::clone(&frame.inner).with_cancel(cancel.clone());
    let fitted = fit.map(|fit| Arc::clone(&fit.inner));

    let engine = Ahead::start(
      Arc::clone(&batch.get().inner),
      steps,
      prefetch,
      cancel,
      move |step, buffer: &mut Batch, _| {
        let first = step * size;

        frame.pack(&rows[first..(first + size).min(rows.len())], fitted.as_deref(), buffer)
      },
    )
    .map_err(|error| PyRuntimeError::new_err(format!("cannot start the pack-ahead thread: {error}")))?;

    Ok(Self {
      engine: Mutex::new(engine),
      batch,
    })
  }

  /// Whether the pack thread is still running.
  #[getter]
  fn running(&self) -> bool {
    self.engine().running()
  }

  /// Stops the thread and waits for it: at most the pack in progress finishes first.
  fn close(&self, py: Python<'_>) {
    // The pack in progress may take a while to finish; the interpreter is free to run meanwhile.
    py.detach(|| self.engine().close());
  }

  /// The iterator itself.
  fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
    slf
  }

  /// The next step's batch: the object `batch` was, refilled; ends after the last step.
  ///
  /// Raises:
  ///     ViewError: This step could not be packed.
  ///     KeyboardInterrupt: Ctrl-C while waiting; the thread is stopped and joined first.
  fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyBatch>>> {
    loop {
      match py.detach(|| self.engine().next_within(POLL)) {
        Next::Step(_) => return Ok(Some(self.batch.clone_ref(py))),
        Next::Failed(error) => return Err(to_py_view(error)),
        Next::Done => return Ok(None),
        Next::Stopped => {
          return Err(PyRuntimeError::new_err(
            "the pack-ahead thread stopped before the last step",
          ));
        }
        Next::Waiting => {
          if let Err(interrupt) = py.check_signals() {
            py.detach(|| self.engine().close());

            return Err(interrupt);
          }
        }
      }
    }
  }
}
