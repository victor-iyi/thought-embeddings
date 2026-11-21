//! The folds of a frame as Python objects: [`PyFoldFrame`] (`FoldFrame`) and the `Frame.folds` call.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::type_object::PyTypeInfo;
use pyo3::types::PyTuple;
use the::view::{Fit, Fitted, FoldFrame, Frame, Masks, Splits, ViewError as Error};

use super::fitted::PyFitted;
use super::frame::PyFrame;
use super::hinted::{Typed, tuple_hint};

tuple_hint!(FoldFramesHint, <PyFoldFrame as PyTypeInfo>::TYPE_HINT);

/// Folds as a `tuple` of `FoldFrame`, typed so in the stubs.
pub(crate) type FoldFrames<'py> = Typed<'py, FoldFramesHint>;

/// Which folds of a split a call takes.
pub(crate) enum Asked {
  /// Every fold of the split, in order.
  All,
  /// These folds, in the order given.
  Some(Vec<usize>),
}

impl Asked {
  /// The fold indexes, with `All` taken as every fold of `splits`.
  pub(crate) fn resolve(self, splits: &Splits) -> Vec<usize> {
    match self {
      Self::All => (0..splits.folds().len()).collect(),
      Self::Some(list) => list,
    }
  }
}

/// A frame inside one fold of a split, with the fit made in it when one was asked for.
///
/// Example:
///     >>> prepared = view.prepare('trial', 'eeg', unit='trial', folds='all', transform='zscore')
///     >>> first = prepared.folds[0]
///     >>> first.fold, first.fitted.frame == first.frame.id
///     (0, True)
#[pyclass(name = "FoldFrame", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyFoldFrame {
  /// The fold's index in the split.
  fold: usize,
  /// The frame inside the fold.
  frame: Arc<Frame>,
  /// The fit made in it.
  fitted: Option<Arc<Fitted>>,
}

impl PyFoldFrame {
  /// The Python object of one fold.
  pub(super) fn of(folded: FoldFrame) -> Self {
    Self {
      fold: folded.fold,
      frame: Arc::new(folded.frame),
      fitted: folded.fitted.map(Arc::new),
    }
  }
}

#[pymethods]
impl PyFoldFrame {
  /// The fold's index in the split.
  #[getter]
  fn fold(&self) -> usize {
    self.fold
  }

  /// The frame inside the fold.
  #[getter]
  fn frame(&self) -> PyFrame {
    PyFrame {
      inner: Arc::clone(&self.frame),
    }
  }

  /// The fit made in `frame`, or None when no transform was asked for.
  #[getter]
  fn fitted(&self) -> Option<PyFitted> {
    self.fitted.as_ref().map(|fitted| PyFitted {
      inner: Arc::clone(fitted),
    })
  }

  /// The fold as Python would describe it.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "FoldFrame(fold={}, epochs={}, fitted={})",
      self.fold,
      self.frame.all().len(),
      self.fitted.is_some()
    )
  }
}

/// The folds as a tuple of `FoldFrame`, built under the interpreter.
///
/// # Errors
///
/// Whatever creating the objects raises.
pub(super) fn tuple_of(py: Python<'_>, folded: Vec<FoldFrame>) -> PyResult<Bound<'_, PyTuple>> {
  let objects = folded
    .into_iter()
    .map(|folded| Py::new(py, PyFoldFrame::of(folded)))
    .collect::<PyResult<Vec<_>>>()?;

  PyTuple::new(py, objects)
}

/// What `Frame.folds` runs: `frame` inside each asked fold, each with `fit` fitted in it.
pub(super) fn folds_job(
  masks: Arc<Masks>,
  splits: Arc<Splits>,
  asked: Asked,
  fit: Option<Fit>,
) -> impl FnOnce(Frame) -> Result<Vec<FoldFrame>, Error> + Send + 'static {
  move |frame: Frame| {
    let folds = asked.resolve(&splits);

    frame.folds(&masks, &splits, &folds, fit.as_ref())
  }
}
