//! The Frame builds: a basis spelt as Verdict names it, and one build run blocking or as a Task.
//!
//! # Examples
//!
//! Shown in use by `tests/view/test_view.py::test_a_fold_gives_every_epoch_one_role_and_packs_each_one_whole`.

use std::sync::Arc;

use pyo3::prelude::*;
use the::store::Cancel;
use the::view::{Basis, Frame, Per, ViewError};

use super::PyFrame;
use crate::choice::Choice;
use crate::view::TransformName;
use crate::view::folds::{Asked, folds_job};
use crate::view::prepare::{fit_of, folds_of};
use crate::view::tables::{PyMasks, PySplits};

use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::task::{PyTask, start_thread};
use crate::view::to_py_view;

/// A basis as Verdict names it: `train_split`, `enrollment` or `unsplit`.
pub(in crate::view) fn basis(basis: Basis) -> String {
  serde_json::to_value(basis)
    .ok()
    .and_then(|value| value.as_str().map(str::to_owned))
    .unwrap_or_default()
}

/// Runs one build of `frame` on a worker thread, under a child of `cancel` that Ctrl-C fires, or a token of its own.
///
/// The build polls that token, not the one `frame` was made with: a token stays fired, so each call needs its own.
///
/// # Errors
///
/// `KeyboardInterrupt` when Ctrl-C stopped the build, and the build's own error, as [`to_py_view`] maps it.
pub(super) fn build<T, F>(
  py: Python<'_>,
  frame: &Arc<Frame>,
  cancel: Option<&Bound<'_, PyCancel>>,
  job: F,
) -> PyResult<T>
where
  T: Send + 'static,
  F: FnOnce(Frame) -> Result<T, ViewError> + Send + 'static,
{
  let cancel: Cancel = job_cancel(cancel.map(Bound::get));
  let frame = Frame::clone(frame).with_cancel(cancel.clone());

  run_cancellable(py, "view", &cancel, to_py_view, move || job(frame))
}

/// Starts one build of `frame` as a Task on a Task thread; `wrap` makes the Python object of its result, on the loop.
///
/// # Errors
///
/// `RuntimeError` outside a running loop, or if the runtime cannot start.
pub(super) fn start<T, F, W>(
  py: Python<'_>,
  frame: &Arc<Frame>,
  cancel: Option<&Bound<'_, PyCancel>>,
  job: F,
  wrap: W,
) -> PyResult<PyTask>
where
  T: Send + 'static,
  F: FnOnce(Frame) -> Result<T, ViewError> + Send + 'static,
  W: FnOnce(Python<'_>, T) -> PyResult<Py<PyAny>> + Send + 'static,
{
  let frame = Arc::clone(frame);

  start_thread(py, "view", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let frame = Frame::clone(&frame).with_cancel(cancel.clone());
    let made = job(frame).map_err(to_py_view)?;

    Ok(Box::new(move |py| wrap(py, made)))
  })
}

impl PyFrame {
  /// The job `folds` and `start_folds` run: the arguments parsed, before any work.
  pub(super) fn folds_job(
    masks: &PyMasks,
    splits: &PySplits,
    folds: Option<&Bound<'_, PyAny>>,
    transform: Option<Choice<TransformName>>,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<Choice<Per>>,
    shrinkage: f64,
  ) -> PyResult<impl FnOnce(Frame) -> Result<Vec<the::view::FoldFrame>, ViewError> + Send + 'static> {
    let asked = folds_of(folds)?.unwrap_or(Asked::All);
    let fit = fit_of(transform, roles, per, shrinkage)?;

    Ok(folds_job(
      Arc::clone(&masks.inner),
      Arc::clone(&splits.inner),
      asked,
      fit,
    ))
  }
}
