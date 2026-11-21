//! A frame as a Python class: [`PyFrame`] (`Frame`), with the helpers its methods and its neighbours share.

use std::sync::Arc;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use the::store::Cancel;
use the::view::{Bands, Basis, Frame, ViewError};

use super::array::{NdArray, array};
use super::band::{PyBandPower, band_spec};
use super::batch::PyBatch;
use super::build::object;
use super::fitted::PyFitted;
use super::folds::{FoldFrames, folds_job, tuple_of};
use super::prepare::{fit_for, fit_of, folds_of};
use super::tables::{PyMasks, PySplits, role};
use super::to_py_view;
use crate::arrays::ints;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::task::{PyTask, start_thread};

/// A basis as Verdict names it: `train_split`, `enrollment` or `unsplit`.
pub(super) fn basis(basis: Basis) -> String {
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
fn start<T, F, W>(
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

// The signature shows the default as a literal, which stubs and the rendered awaitables can print; this keeps it the
// library's.
const _: () = assert!(Bands::TRANSITION_HZ == 1.0);

/// Epoch rows from a one-dimensional NumPy array of `uint32`, `int64` or `uint64` (read through the buffer protocol,
/// one copy), or from any sequence of ints.
///
/// # Errors
///
/// `TypeError` if `rows` is none of those; `OverflowError` if a value is not a `u32`.
pub(crate) fn rows_of(py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
  let narrow =
    |value: i128| u32::try_from(value).map_err(|_| PyOverflowError::new_err(format!("epoch row {value} is not a u32")));

  if let Ok(buffer) = PyBuffer::<u32>::get(rows)
    && buffer.dimensions() == 1
  {
    return buffer.to_vec(py);
  }

  // NumPy's default integer: index arithmetic on a frame's rows gives these.
  if let Ok(buffer) = PyBuffer::<i64>::get(rows)
    && buffer.dimensions() == 1
  {
    return buffer
      .to_vec(py)?
      .into_iter()
      .map(|row| narrow(i128::from(row)))
      .collect();
  }

  if let Ok(buffer) = PyBuffer::<u64>::get(rows)
    && buffer.dimensions() == 1
  {
    return buffer
      .to_vec(py)?
      .into_iter()
      .map(|row| narrow(i128::from(row)))
      .collect();
  }

  ints(py, "epoch rows", rows)
}

/// A view's epochs read one way: kept channels, reference and rate, optionally inside one fold of a split.
///
/// Fits are made in a frame and batches packed from it.
///
/// An epoch is named by its row of `Epochs.table`, as a `uint32`. A frame stores nothing; its `id` names everything it
/// was derived from, and a fit is only applied in the frame it was fitted in.
///
/// Example:
///     >>> frame = view.frame(epochs, reference='average').fold(masks, splits, 0)
///     >>> fit = frame.fit('zscore')
///     >>> batch = frame.pack(frame.role('train')[:32], fit)
///     >>> batch.samples.shape[1] == len(frame.channels)
///     True
#[pyclass(name = "Frame", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyFrame {
  /// The Rust frame.
  pub(crate) inner: Arc<Frame>,
}

impl PyFrame {
  /// The job `folds` and `start_folds` run: the arguments parsed, before any work.
  fn folds_job(
    masks: &PyMasks,
    splits: &PySplits,
    folds: Option<&Bound<'_, PyAny>>,
    transform: Option<&str>,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<&str>,
    shrinkage: f64,
  ) -> PyResult<impl FnOnce(Frame) -> Result<Vec<the::view::FoldFrame>, ViewError> + Send + 'static> {
    let asked = folds_of(folds)?.unwrap_or(super::folds::Asked::All);
    let fit = fit_of(transform, roles, per, shrinkage)?;

    Ok(folds_job(
      Arc::clone(&masks.inner),
      Arc::clone(&splits.inner),
      asked,
      fit,
    ))
  }
}

#[pymethods]
impl PyFrame {
  /// The key naming everything the frame was derived from, as 64 hex characters.
  #[getter]
  fn id(&self) -> String {
    self.inner.id().to_hex()
  }

  /// The kept channels' names, in output order.
  #[getter]
  fn channels(&self) -> Vec<String> {
    self.inner.channels().to_vec()
  }

  /// The rate of every row the frame reads, in Hz.
  #[getter]
  fn rate_hz(&self) -> f64 {
    self.inner.rate_hz()
  }

  /// The dataset's subjects, sorted: a subject index in a batch is a row of this list.
  #[getter]
  fn subjects(&self) -> Vec<String> {
    self.inner.subjects().to_vec()
  }

  /// The fold's index in its split, or None outside a fold.
  #[getter]
  fn fold_index(&self) -> Option<usize> {
    self.inner.fold_index()
  }

  /// Every epoch of the selected recordings, as rows of the epochs table, rising.
  #[getter]
  fn all<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.inner, |frame| Ok(frame.all()), &[])
  }

  /// Every epoch row's length in rows at the frame's rate, by row of the epochs table.
  ///
  /// An epoch the frame does not hold has 0. A sampler buckets by these.
  #[getter]
  fn lengths<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.inner, |frame| Ok(frame.lengths()), &[])
  }

  /// The epochs in one role of the frame's fold, as rows of the epochs table, rising; empty outside a fold.
  ///
  /// Args:
  ///     role: The role.
  ///
  /// Returns:
  ///     The rows.
  #[pyo3(signature = (role: "typing.Literal['train', 'validation', 'test', 'calibration']"))]
  fn role<'py>(&self, py: Python<'py>, role: &str) -> PyResult<NdArray<'py, u32>> {
    let role = self::role(role)?;

    array(py, &self.inner, |frame| Ok(frame.role(role)), &[])
  }

  /// The same frame inside one fold of a split: each epoch takes its unit's role.
  ///
  /// Args:
  ///     masks: Masks over the frame's epochs, of the split's unit kind.
  ///     splits: The split.
  ///     fold: The fold's index in `splits.folds`.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The frame in the fold; its `id` changes, so fits do not carry over between folds.
  ///
  /// Raises:
  ///     ViewError: The masks are over other epochs, of another unit kind than the split, or the fold does not exist.
  #[pyo3(signature = (masks, splits, fold, *, cancel = None) -> "Frame")]
  fn fold(
    &self,
    py: Python<'_>,
    masks: &PyMasks,
    splits: &PySplits,
    fold: usize,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<Self> {
    let (masks, splits) = (Arc::clone(&masks.inner), Arc::clone(&splits.inner));
    let folded = build(py, &self.inner, cancel, move |frame| frame.fold(&masks, &splits, fold))?;

    Ok(Self {
      inner: Arc::new(folded),
    })
  }

  /// Starts `fold` and returns its `Task` at once: the frame is derived on a Task thread.
  ///
  /// Args:
  ///     masks: Masks over the frame's epochs.
  ///     splits: The split.
  ///     fold: The fold's index in `splits.folds`.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Frame` `fold` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (masks, splits, fold, *, cancel = None))]
  fn start_fold(
    &self,
    py: Python<'_>,
    masks: &PyMasks,
    splits: &PySplits,
    fold: usize,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let (masks, splits) = (Arc::clone(&masks.inner), Arc::clone(&splits.inner));

    start(
      py,
      &self.inner,
      cancel,
      move |frame| frame.fold(&masks, &splits, fold),
      |py, folded| {
        object(
          py,
          Self {
            inner: Arc::new(folded),
          },
        )
      },
    )
  }

  /// The frame inside several folds of a split in one call, each with the transform fitted in it.
  ///
  /// Each entry is what `fold` and then `fit` give for that fold: the frames are derived side by side and the fits
  /// made one after another in the order given, so a whole fold set-up crosses into Rust once.
  ///
  /// Args:
  ///     masks: Masks over the frame's epochs, of the split's unit kind.
  ///     splits: The split.
  ///     folds: The folds' indexes in `splits.folds`, in the order wanted; `'all'`, or None, is every fold, in order.
  ///     transform: `zscore` or `euclidean` to fit in each fold's frame; no fit when None.
  ///     roles: The roles whose epochs each fit sees, as `fit` takes them.
  ///     per: Pool every subject, or fit each on its own, as `fit` takes it.
  ///     shrinkage: For `euclidean`, how far the covariance is pulled toward its mean eigenvalue, 0 to 1.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     One `FoldFrame` per fold, in the order given.
  ///
  /// Raises:
  ///     ValueError: An unknown transform, role or fold list.
  ///     ViewError: The masks are over other epochs or of another unit kind than the split, a fold does not exist, or
  ///         a fit fails; the first failing fold is the one reported.
  #[pyo3(signature = (
    masks,
    splits,
    folds: "typing.Iterable[int] | typing.Literal['all'] | None" = None,
    *,
    transform: "typing.Literal['zscore', 'euclidean'] | None" = None,
    roles: "typing.Literal['train', 'validation', 'test', 'calibration'] | typing.Iterable[str] | None" = None,
    per: "typing.Literal['pool', 'subject'] | None" = None,
    shrinkage = 0.0,
    cancel = None,
  ))]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn folds<'py>(
    &self,
    py: Python<'py>,
    masks: &PyMasks,
    splits: &PySplits,
    folds: Option<&Bound<'_, PyAny>>,
    transform: Option<&str>,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<&str>,
    shrinkage: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<FoldFrames<'py>> {
    let job = Self::folds_job(masks, splits, folds, transform, roles, per, shrinkage)?;

    Ok(FoldFrames::new(
      tuple_of(py, build(py, &self.inner, cancel, job)?)?.into_any(),
    ))
  }

  /// Starts `folds` and returns its `Task` at once: the folds are derived and fitted on a Task thread.
  ///
  /// Args:
  ///     masks: Masks over the frame's epochs.
  ///     splits: The split.
  ///     folds: The folds' indexes in the order wanted, or `'all'`.
  ///     transform: The transform to fit in each fold's frame, if any.
  ///     roles: The roles whose epochs each fit sees.
  ///     per: Pool every subject, or fit each on its own.
  ///     shrinkage: For `euclidean`, the covariance shrinkage.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the tuple `folds` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (masks, splits, folds = None, *, transform = None, roles = None, per = None, shrinkage = 0.0, cancel = None))]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn start_folds(
    &self,
    py: Python<'_>,
    masks: &PyMasks,
    splits: &PySplits,
    folds: Option<&Bound<'_, PyAny>>,
    transform: Option<&str>,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<&str>,
    shrinkage: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let job = Self::folds_job(masks, splits, folds, transform, roles, per, shrinkage)?;

    start(py, &self.inner, cancel, job, |py, folded| {
      Ok(tuple_of(py, folded)?.into_any().unbind())
    })
  }

  /// A transform fitted in this frame: stored once per (frame, spec), read after.
  ///
  /// Args:
  ///     transform: `zscore` (per-channel mean and standard deviation) or `euclidean` (alignment by the inverse
  ///         square root of the mean epoch covariance).
  ///     roles: The roles whose epochs the fit sees; by default the training role for `zscore` and every role for
  ///         `euclidean`. Outside a fold every epoch is seen.
  ///     per: Pool every subject, or fit each on its own; by default `pool` for `zscore`, `subject` for `euclidean`.
  ///     shrinkage: For `euclidean`, how far the covariance is pulled toward its mean eigenvalue, 0 to 1.
  ///     cancel: Stops the fit when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The fit, whose `basis` says what it saw.
  ///
  /// Raises:
  ///     ViewError: No role, a shrinkage outside 0 to 1, or no epoch to see.
  #[pyo3(signature = (
    transform: "typing.Literal['zscore', 'euclidean']",
    *,
    roles: "typing.Literal['train', 'validation', 'test', 'calibration'] | typing.Iterable[str] | None" = None,
    per: "typing.Literal['pool', 'subject'] | None" = None,
    shrinkage = 0.0,
    cancel = None,
  ) -> "Fitted")]
  fn fit(
    &self,
    py: Python<'_>,
    transform: &str,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<&str>,
    shrinkage: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyFitted> {
    let fit = fit_for(transform, roles, per, shrinkage)?;
    let fitted = build(py, &self.inner, cancel, move |frame| frame.fit(&fit))?;

    Ok(PyFitted {
      inner: Arc::new(fitted),
    })
  }

  /// Starts `fit` and returns its `Task` at once: the fit is made on a Task thread.
  ///
  /// Args:
  ///     transform: `zscore` or `euclidean`.
  ///     roles: The roles whose epochs the fit sees.
  ///     per: Pool every subject, or fit each on its own.
  ///     shrinkage: For `euclidean`, the covariance shrinkage.
  ///     cancel: Stops the fit when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Fitted` `fit` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (transform, *, roles = None, per = None, shrinkage = 0.0, cancel = None))]
  fn start_fit(
    &self,
    py: Python<'_>,
    transform: &str,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<&str>,
    shrinkage: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let fit = fit_for(transform, roles, per, shrinkage)?;

    start(
      py,
      &self.inner,
      cancel,
      move |frame| frame.fit(&fit),
      |py, fitted| {
        object(
          py,
          PyFitted {
            inner: Arc::new(fitted),
          },
        )
      },
    )
  }

  /// Packs epochs into a batch, through a fit if given.
  ///
  /// Every sample is read once and written once, each epoch on its own core.
  ///
  /// Args:
  ///     rows: The epochs, as rows of the epochs table in the order wanted: a `uint32` array or any ints.
  ///     fit: A fit made in this frame.
  ///     out: A batch to refill; its buffers are reused when no array of it is still held, else replaced. A new batch
  ///         when None.
  ///
  /// Returns:
  ///     The batch: `out` when given.
  ///
  /// Raises:
  ///     ViewError: The fit was made in another frame, a row is not in the frame, or an epoch's subject was not
  ///         fitted.
  #[pyo3(signature = (rows, fit = None, out = None) -> "Batch")]
  fn pack(
    &self,
    py: Python<'_>,
    rows: &Bound<'_, PyAny>,
    fit: Option<&PyFitted>,
    out: Option<Py<PyBatch>>,
  ) -> PyResult<Py<PyBatch>> {
    let rows = rows_of(py, rows)?;
    let out = match out {
      Some(out) => out,
      None => Py::new(py, PyBatch::default())?,
    };

    let (frame, fitted) = (Arc::clone(&self.inner), fit.map(|fit| Arc::clone(&fit.inner)));
    let held = Arc::clone(&out.get().inner);

    // The ring skips every buffer being packed ahead, queued, shown or held by an array.
    py.detach(move || held.pack(|batch| frame.pack(&rows, fitted.as_deref(), batch)))
      .map_err(to_py_view)?;

    Ok(out)
  }

  /// Every epoch's band power in this frame, stored once per (frame without its fold, bands) and mapped after.
  ///
  /// Each run is band-passed whole, a long run in overlapping blocks, in the frequency domain (zero-phase,
  /// raised-cosine edges) and its analytic envelope averaged over each epoch's rows.
  ///
  /// Args:
  ///     bands: `(name, low_hz, high_hz)` per band; the classic delta, theta, alpha, beta and gamma when None.
  ///     measure: Average the envelope (`amplitude`) or its square (`power`).
  ///     transition: How far outside each edge the gain falls to zero, in Hz; positive.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The band power.
  ///
  /// Raises:
  ///     ValueError: No band, or a measure that is not `amplitude` or `power`.
  ///     ViewError: A band is not inside 0 to half the frame's rate, or the transition is not finite and positive.
  #[pyo3(signature = (
    bands: "list[tuple[str, float, float]] | None" = None,
    measure: "typing.Literal['amplitude', 'power']" = "amplitude",
    transition = 1.0,
    *,
    cancel = None,
  ) -> "BandPower")]
  fn band_power(
    &self,
    py: Python<'_>,
    bands: Option<Vec<(String, f64, f64)>>,
    measure: &str,
    transition: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyBandPower> {
    let spec = band_spec(bands, measure, transition)?;
    let power = build(py, &self.inner, cancel, move |frame| frame.band_power(&spec))?;

    Ok(PyBandPower { inner: Arc::new(power) })
  }

  /// Starts `band_power` and returns its `Task` at once: the band power is computed on a Task thread.
  ///
  /// Args:
  ///     bands: `(name, low_hz, high_hz)` per band; the classic five when None.
  ///     measure: Average the envelope (`amplitude`) or its square (`power`).
  ///     transition: How far outside each edge the gain falls to zero, in Hz.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `BandPower` `band_power` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (
    bands: "list[tuple[str, float, float]] | None" = None,
    measure = "amplitude",
    transition = 1.0,
    *,
    cancel = None,
  ))]
  fn start_band_power(
    &self,
    py: Python<'_>,
    bands: Option<Vec<(String, f64, f64)>>,
    measure: &str,
    transition: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let spec = band_spec(bands, measure, transition)?;

    start(
      py,
      &self.inner,
      cancel,
      move |frame| frame.band_power(&spec),
      |py, power| object(py, PyBandPower { inner: Arc::new(power) }),
    )
  }

  /// The number of epochs the frame holds: `len(frame.all)`.
  ///
  /// Returns:
  ///     The count.
  fn __len__(&self) -> usize {
    self.inner.all().len()
  }

  /// The frame as Python would describe it.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "Frame(channels={}, rate_hz={}, epochs={}, fold={:?})",
      self.inner.channels().len(),
      self.inner.rate_hz(),
      self.inner.all().len(),
      self.inner.fold_index()
    )
  }
}
