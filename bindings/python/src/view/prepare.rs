//! `View.prepare`: every view of a fold set-up in one crossing, and the arguments it shares with `Frame.fit`.

use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use the::ir::EventKind;
use the::store::Closed;
use the::view::{Epoch, Fit, FoldFrame, Per, Prepared, Role, Signal, Split, View, ViewError as Error};

use super::build::{epoch_spec, signal_of, split_spec};
use super::fitted::PyFitted;
use super::folds::{Asked, PyFoldFrame};
use super::frame::PyFrame;
use super::tables::{PyEpochs, PyMasks, PyNan, PySplits};
use crate::choice::parse;

/// A transform `Frame.fit` and `View.prepare` take, by name: its parameters are separate arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(rename_all = "lowercase", kind = "transform")]
pub(crate) enum TransformName {
  /// Per channel: subtract the mean, divide by the standard deviation.
  Zscore,
  /// Euclidean alignment, shrunk by `shrinkage`.
  Euclidean,
}

/// Role names from one name or any iterable of names (a list, a tuple, a set).
///
/// # Errors
///
/// `TypeError` if `roles` is neither a string nor an iterable of strings.
fn role_names(roles: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
  if let Ok(one) = roles.extract::<String>() {
    return Ok(vec![one]);
  }

  roles
    .try_iter()
    .and_then(|names| names.map(|name| name?.extract::<String>()).collect())
    .map_err(|_| PyTypeError::new_err("roles must be a role name or an iterable of role names"))
}

/// The fit `Frame.fit` and the batch forms take their arguments as; `None` when no transform is asked for.
///
/// # Errors
///
/// `ValueError` for an unknown transform, role or `per`, or a shrinkage that does not belong to the transform;
/// `TypeError` for roles that are not names.
pub(super) fn fit_of(
  transform: Option<&str>,
  roles: Option<&Bound<'_, PyAny>>,
  per: Option<&str>,
  shrinkage: f64,
) -> PyResult<Option<Fit>> {
  let Some(transform) = transform else {
    if roles.is_some() || per.is_some() || shrinkage != 0.0 {
      return Err(PyValueError::new_err(
        "roles, per and shrinkage apply to a transform; give one",
      ));
    }

    return Ok(None);
  };

  let mut fit = match parse::<TransformName>(transform)? {
    TransformName::Zscore if shrinkage != 0.0 => {
      return Err(PyValueError::new_err("shrinkage applies to euclidean, not zscore"));
    }
    TransformName::Zscore => Fit::zscore(),
    TransformName::Euclidean => Fit::euclidean(shrinkage),
  };

  if let Some(roles) = roles {
    let roles: Vec<Role> = role_names(roles)?
      .iter()
      .map(|name| parse::<Role>(name))
      .collect::<PyResult<_>>()?;
    fit = fit.roles_of(&roles);
  }

  if let Some(per) = per {
    fit = fit.per_of(parse::<Per>(per)?);
  }

  Ok(Some(fit))
}

/// The fit for a transform that is given, as `Frame.fit` takes its arguments.
///
/// # Errors
///
/// As [`fit_of`].
pub(super) fn fit_for(
  transform: &str,
  roles: Option<&Bound<'_, PyAny>>,
  per: Option<&str>,
  shrinkage: f64,
) -> PyResult<Fit> {
  fit_of(Some(transform), roles, per, shrinkage)?.ok_or_else(|| PyValueError::new_err("a transform is needed"))
}

/// The folds a call asked for: `'all'`, or any iterable of fold indexes; `None` when not asked.
///
/// # Errors
///
/// `ValueError` for a string other than `'all'`; `TypeError` for something that is not an iterable of ints.
pub(crate) fn folds_of(folds: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Asked>> {
  let Some(folds) = folds else {
    return Ok(None);
  };

  if let Ok(word) = folds.extract::<String>() {
    return if word == "all" {
      Ok(Some(Asked::All))
    } else {
      Err(PyValueError::new_err(format!(
        "folds must be 'all' or fold indexes, not {word:?}"
      )))
    };
  }

  folds
    .try_iter()
    .and_then(|items| items.map(|item| item?.extract::<usize>()).collect::<PyResult<Vec<_>>>())
    .map(|list| Some(Asked::Some(list)))
    .map_err(|_| PyTypeError::new_err("folds must be 'all' or an iterable of fold indexes"))
}

/// What `View.prepare` was asked, as the Python arguments spell it.
pub(super) struct Wanted<'a, 'py> {
  /// The anchor event kind of the epochs.
  pub(super) anchor: &'a str,
  /// The stream's name.
  pub(super) stream: &'a str,
  /// The masks' and the split's unit kind.
  pub(super) unit: &'a str,
  /// The epochs' window around each anchor.
  pub(super) window: Option<(i64, i64)>,
  /// The epochs' segment policy.
  pub(super) policy: &'a str,
  /// The epochs' containment.
  pub(super) containment: &'a str,
  /// The split's protocol.
  pub(super) protocol: &'a str,
  /// The split's seed.
  pub(super) seed: u64,
  /// The split's percent.
  pub(super) percent: u8,
  /// The frame's reference.
  pub(super) reference: &'a str,
  /// The frame's rate.
  pub(super) rate: Option<f64>,
  /// The one fold the frame is put in.
  pub(super) fold: Option<usize>,
  /// The folds to prepare.
  pub(super) folds: Option<&'a Bound<'py, PyAny>>,
  /// The fit's transform.
  pub(super) transform: Option<&'a str>,
  /// The fit's roles.
  pub(super) roles: Option<&'a Bound<'py, PyAny>>,
  /// The fit's pooling.
  pub(super) per: Option<&'a str>,
  /// The fit's shrinkage.
  pub(super) shrinkage: f64,
}

/// A parsed `View.prepare` call: everything the build needs, owned.
pub(super) struct Request {
  /// The epoch spec.
  epoch: Epoch,
  /// The masks' unit kind.
  unit: EventKind,
  /// The split spec.
  split: Split,
  /// The frame's signal.
  signal: Signal,
  /// The one fold.
  fold: Option<usize>,
  /// The folds.
  folds: Option<Asked>,
  /// The fit.
  fit: Option<Fit>,
}

impl Request {
  /// Parses the arguments, before any work.
  ///
  /// # Errors
  ///
  /// `ValueError` when `fold` and `folds` are both given or any argument is unknown or out of range.
  pub(super) fn parse(wanted: &Wanted<'_, '_>) -> PyResult<Self> {
    if wanted.fold.is_some() && wanted.folds.is_some() {
      return Err(PyValueError::new_err("give fold or folds, not both"));
    }

    Ok(Self {
      epoch: epoch_spec(
        wanted.anchor,
        wanted.stream,
        wanted.window,
        wanted.policy,
        wanted.containment,
      )?,
      unit: parse::<EventKind>(wanted.unit)?,
      split: split_spec(wanted.protocol, wanted.unit, wanted.seed, wanted.percent)?,
      signal: signal_of(wanted.reference, wanted.rate),
      fold: wanted.fold,
      folds: folds_of(wanted.folds)?,
      fit: fit_of(wanted.transform, wanted.roles, wanted.per, wanted.shrinkage)?,
    })
  }

  /// Builds every view in one call, and the folds when they were asked for.
  ///
  /// # Errors
  ///
  /// The first error, in the order the views are built.
  pub(super) fn run(self, view: &View) -> Result<Done, Error> {
    let Some(asked) = self.folds else {
      let prepared = view.prepare(
        &self.epoch,
        self.unit,
        &self.split,
        &self.signal,
        self.fold,
        self.fit.as_ref(),
      )?;

      return Ok(Done {
        prepared,
        folds: Vec::new(),
      });
    };

    let prepared = view.prepare(&self.epoch, self.unit, &self.split, &self.signal, None, None)?;
    let list = asked.resolve(&prepared.splits);
    let folds = prepared
      .frame
      .folds(&prepared.masks, &prepared.splits, &list, self.fit.as_ref())?;

    Ok(Done { prepared, folds })
  }
}

/// What a prepare built: the views, and the folds when they were asked for.
pub(super) struct Done {
  /// The views, the base frame when folds were asked for.
  prepared: Prepared,
  /// The folds, in the order asked.
  folds: Vec<FoldFrame>,
}

/// Every view of a fold set-up: the epochs, NaN runs, masks, split and frame, and the fit or the folds asked for.
///
/// With `fold` the frame is inside that fold and `fitted` is the fit made in it; with `folds` the frame is the base
/// frame, `fitted` is None and `folds` holds each fold's frame and fit; with neither, a transform is fitted in the
/// unsplit frame.
///
/// Example:
///     >>> prepared = view.prepare('trial', 'eeg', unit='trial', fold=0, transform='zscore')
///     >>> prepared.frame.fold_index, prepared.fitted.basis
///     (0, 'train_split')
#[pyclass(name = "Prepared", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyPrepared {
  /// The epochs.
  epochs: Arc<the::view::Epochs>,
  /// The NaN runs.
  nan: Arc<the::view::Nan>,
  /// The masks.
  masks: Arc<the::view::Masks>,
  /// The split.
  splits: Arc<the::view::Splits>,
  /// The frame.
  frame: Arc<the::view::Frame>,
  /// The fit.
  fitted: Option<Arc<the::view::Fitted>>,
  /// The folds.
  folds: Vec<Py<PyFoldFrame>>,
}

impl PyPrepared {
  /// The Python object of what was built, under the interpreter.
  ///
  /// # Errors
  ///
  /// Whatever creating the fold objects raises.
  pub(super) fn of(py: Python<'_>, done: Done) -> PyResult<Self> {
    let Done { prepared, folds } = done;

    Ok(Self {
      epochs: Arc::new(prepared.epochs),
      nan: Arc::new(prepared.nan),
      masks: Arc::new(prepared.masks),
      splits: Arc::new(prepared.splits),
      frame: Arc::new(prepared.frame),
      fitted: prepared.fitted.map(Arc::new),
      folds: folds
        .into_iter()
        .map(|folded| Py::new(py, PyFoldFrame::of(folded)))
        .collect::<PyResult<_>>()?,
    })
  }
}

#[pymethods]
impl PyPrepared {
  /// The epochs.
  #[getter]
  fn epochs(&self) -> PyEpochs {
    PyEpochs {
      inner: Arc::clone(&self.epochs),
    }
  }

  /// The NaN runs of the epochs' stream.
  #[getter]
  fn nan(&self) -> PyNan {
    PyNan {
      inner: Arc::clone(&self.nan),
    }
  }

  /// The masks over the epochs.
  #[getter]
  fn masks(&self) -> PyMasks {
    PyMasks {
      inner: Arc::clone(&self.masks),
    }
  }

  /// The split.
  #[getter]
  fn splits(&self) -> PySplits {
    PySplits {
      inner: Arc::clone(&self.splits),
    }
  }

  /// The frame: inside the fold when `fold` was given, else the base frame.
  #[getter]
  fn frame(&self) -> PyFrame {
    PyFrame {
      inner: Arc::clone(&self.frame),
    }
  }

  /// The fit made in `frame` when `fold` or no folds were asked for and a transform was given, else None.
  #[getter]
  fn fitted(&self) -> Option<PyFitted> {
    self.fitted.as_ref().map(|fitted| PyFitted {
      inner: Arc::clone(fitted),
    })
  }

  /// The folds asked for with `folds`, in the order asked; empty otherwise.
  #[getter]
  fn folds<'py>(&self, py: Python<'py>) -> PyResult<super::folds::FoldFrames<'py>> {
    let objects: Vec<Py<PyFoldFrame>> = self.folds.iter().map(|folded| folded.clone_ref(py)).collect();

    Ok(super::folds::FoldFrames::new(PyTuple::new(py, objects)?.into_any()))
  }

  /// The prepared views as Python would describe them.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "Prepared(epochs={}, frame_epochs={}, fitted={}, folds={})",
      self.epochs.len(),
      self.frame.all().len(),
      self.fitted.is_some(),
      self.folds.len()
    )
  }
}
