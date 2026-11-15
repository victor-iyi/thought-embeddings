//! Frames, fits and batches as Python classes: [`PyFrame`] (`Frame`), [`PyFitted`] (`Fitted`) and [`PyBatch`]
//! (`Batch`).

use std::sync::{Arc, Mutex, PoisonError};

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use the::view::{Bands, Basis, Batch, Fit, Fitted, Frame, Per, Role, Transform, ViewError};

use super::array::{NdArray, Record, array};
use super::band::PyBandPower;
use super::tables::{PyMasks, PySplits, ROLE_NAMES, outcome, record, role};
use super::{parse, to_py_view};
use crate::arrays::ints;
use crate::convert::repr;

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

/// A basis as Verdict names it: `train_split`, `enrollment` or `unsplit`.
fn basis(basis: Basis) -> String {
  serde_json::to_value(basis)
    .ok()
    .and_then(|value| value.as_str().map(str::to_owned))
    .unwrap_or_default()
}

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
  ///
  /// Returns:
  ///     The frame in the fold; its `id` changes, so fits do not carry over between folds.
  ///
  /// Raises:
  ///     ViewError: The masks are over other epochs, of another unit kind than the split, or the fold does not exist.
  #[pyo3(signature = (masks, splits, fold) -> "Frame")]
  fn fold(&self, py: Python<'_>, masks: &PyMasks, splits: &PySplits, fold: usize) -> PyResult<Self> {
    let (frame, masks, splits) = (
      Arc::clone(&self.inner),
      Arc::clone(&masks.inner),
      Arc::clone(&splits.inner),
    );

    let folded = py
      .detach(move || Frame::clone(&frame).fold(&masks, &splits, fold))
      .map_err(to_py_view)?;

    Ok(Self {
      inner: Arc::new(folded),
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
  ) -> "Fitted")]
  fn fit(
    &self,
    py: Python<'_>,
    transform: &str,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<&str>,
    shrinkage: f64,
  ) -> PyResult<PyFitted> {
    let mut fit = match transform {
      "zscore" if shrinkage != 0.0 => {
        return Err(PyValueError::new_err("shrinkage applies to euclidean, not zscore"));
      }
      "zscore" => Fit::zscore(),
      "euclidean" => Fit::euclidean(shrinkage),
      other => {
        return Err(PyValueError::new_err(format!(
          "unknown transform {other:?}; choose zscore or euclidean"
        )));
      }
    };

    if let Some(roles) = roles {
      let roles: Vec<Role> = role_names(roles)?
        .iter()
        .map(|name| role(name))
        .collect::<PyResult<_>>()?;
      fit = fit.roles_of(&roles);
    }

    if let Some(per) = per {
      fit = fit.per_of(parse::<Per>("per", per, &["pool", "subject"])?);
    }

    let frame = Arc::clone(&self.inner);
    let fitted = py.detach(move || frame.fit(&fit)).map_err(to_py_view)?;

    Ok(PyFitted {
      inner: Arc::new(fitted),
    })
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
    let held = &out.get().inner;

    py.detach(move || {
      let mut ring = held.lock().unwrap_or_else(PoisonError::into_inner);

      ring.pack(|batch| frame.pack(&rows, fitted.as_deref(), batch))
    })
    .map_err(to_py_view)?;

    Ok(out)
  }

  /// Every epoch's band power in this frame, stored once per (frame without its fold, bands) and mapped after.
  ///
  /// Each span is band-passed whole in the frequency domain (zero-phase, raised-cosine edges) and its analytic
  /// envelope averaged over each epoch's rows.
  ///
  /// Args:
  ///     bands: `(name, low_hz, high_hz)` per band; the classic delta, theta, alpha, beta and gamma when None.
  ///     measure: Average the envelope (`amplitude`) or its square (`power`).
  ///     transition: How far outside each edge the gain falls to zero, in Hz; positive.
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
    transition = Bands::TRANSITION_HZ,
  ) -> "BandPower")]
  fn band_power(
    &self,
    py: Python<'_>,
    bands: Option<Vec<(String, f64, f64)>>,
    measure: &str,
    transition: f64,
  ) -> PyResult<PyBandPower> {
    super::band::band_power(py, &self.inner, bands, measure, transition)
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

/// A fitted transform: applied by `Frame.pack` in the frame it was fitted in only.
///
/// Example:
///     >>> fit = frame.fit('zscore')
///     >>> fit.basis
///     'train_split'
#[pyclass(name = "Fitted", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyFitted {
  /// The Rust fit.
  pub(crate) inner: Arc<Fitted>,
}

#[pymethods]
impl PyFitted {
  /// The fit as Python would describe it: what it saw, the frame it belongs to and which artifact.
  ///
  /// Returns:
  ///     The text, with the first eight characters of each key.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    let (frame, key) = (self.inner.frame().to_hex(), self.inner.key().to_hex());

    Ok(format!(
      "Fitted(basis={}, frame={}, key={}, outcome={})",
      repr(py, basis(self.inner.basis()))?,
      repr(py, frame.get(..8).unwrap_or(&frame))?,
      repr(py, key.get(..8).unwrap_or(&key))?,
      repr(py, outcome(self.inner.outcome()))?
    ))
  }

  /// The artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key().to_hex()
  }

  /// Whether this call built the artifact (`'created'`) or found it (`'hit'`).
  #[getter]
  fn outcome(&self) -> String {
    outcome(self.inner.outcome())
  }

  /// The id of the frame it was fitted in.
  #[getter]
  fn frame(&self) -> String {
    self.inner.frame().to_hex()
  }

  /// What the fit saw, as Verdict names it: `train_split`, `enrollment` or `unsplit`.
  ///
  /// `enrollment` means the held-out subject's own epochs too; `unsplit`, a frame outside any fold.
  #[getter]
  fn basis(&self) -> String {
    basis(self.inner.basis())
  }

  /// The fit's report: spec, basis, frame, channels, rate, and what each group saw.
  #[getter]
  fn report<'py>(&self, py: Python<'py>) -> PyResult<Record<'py>> {
    record(py, self.inner.report()).map(Record)
  }

  /// Each group's subject (a row of `Frame.subjects`), or `UNSET` for the pooled group.
  #[getter]
  fn groups<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.inner, |fitted| Ok(fitted.groups()), &[])
  }

  /// One group's shift, one value per channel: the means a z-score subtracts, zeros for an alignment.
  ///
  /// Args:
  ///     group: The group's index in `groups`.
  ///
  /// Returns:
  ///     The shift, float32.
  #[pyo3(signature = (group = 0))]
  fn shift<'py>(&self, py: Python<'py>, group: usize) -> PyResult<NdArray<'py, f32>> {
    self.check(group)?;

    array(py, &self.inner, |fitted| Ok(fitted.shift(group)), &[])
  }

  /// One group's scales (a z-score, one per channel) or matrix (an alignment, channels by channels).
  ///
  /// Args:
  ///     group: The group's index in `groups`.
  ///
  /// Returns:
  ///     The scales or the matrix, float32.
  #[pyo3(signature = (group = 0))]
  fn matrix<'py>(&self, py: Python<'py>, group: usize) -> PyResult<NdArray<'py, f32>> {
    self.check(group)?;

    let trailing = match self.inner.report().fit.transform() {
      Transform::ZScore => vec![],
      Transform::Euclidean { .. } => vec![self.inner.report().channels.len()],
    };

    array(py, &self.inner, |fitted| Ok(fitted.matrix(group)), &trailing)
  }
}

impl PyFitted {
  /// Refuses a group the fit does not have.
  ///
  /// # Errors
  ///
  /// `IndexError` naming the groups.
  fn check(&self, group: usize) -> PyResult<()> {
    if group < self.inner.groups().len() {
      return Ok(());
    }

    Err(pyo3::exceptions::PyIndexError::new_err(format!(
      "the fit has {} groups, not group {group}",
      self.inner.groups().len()
    )))
  }
}

/// Epochs packed for a model: every epoch's rows end to end, unpadded, with offsets and what each epoch is.
///
/// `samples` is `(rows, channels)` float32; epoch `i` is rows `offsets[i]:offsets[i + 1]`. Rows whose source had a gap
/// read zero and are 0 in `valid`. Every array is a read-only view of the batch, without a copy.
///
/// Example:
///     >>> batch = frame.pack(frame.role('train')[:8], fit)
///     >>> first = batch.samples[batch.offsets[0]:batch.offsets[1]]
#[pyclass(name = "Batch", module = "thought_embeddings.view", frozen)]
#[derive(Default)]
pub(crate) struct PyBatch {
  /// The buffers, and which one the batch shows now.
  inner: Mutex<Ring>,
}

// A training loop keeps the last step's arrays (a tensor made from them) while it packs the next, so a lone buffer
// would never be free to refill. Three let the step being read, the step being packed and one in flight to a device
// each have their own, and a loop that keeps nothing reuses the first.
/// The most buffers a batch keeps.
const RING: usize = 3;

/// A batch's buffers: a buffer is refilled only while no array of it is held.
#[derive(Default)]
struct Ring {
  /// The buffers.
  slots: Vec<Arc<Batch>>,
  /// The one the batch shows.
  current: usize,
}

impl Ring {
  /// Packs with `fill` into the first buffer nothing else holds, else into a new one (replacing the oldest past
  /// [`RING`]); that buffer becomes the current one.
  fn pack(&mut self, fill: impl FnOnce(&mut Batch) -> Result<(), ViewError>) -> Result<(), ViewError> {
    if let Some(at) = self
      .slots
      .iter()
      .position(|slot| Arc::strong_count(slot) == 1 && Arc::weak_count(slot) == 0)
      && let Some(batch) = Arc::get_mut(&mut self.slots[at])
    {
      fill(batch)?;
      self.current = at;

      return Ok(());
    }

    let mut batch = Batch::default();
    fill(&mut batch)?;

    if self.slots.len() < RING {
      self.slots.push(Arc::new(batch));
      self.current = self.slots.len() - 1;
    } else {
      self.current = (self.current + 1) % RING;
      self.slots[self.current] = Arc::new(batch);
    }

    Ok(())
  }
}

impl PyBatch {
  /// The batch as it is now.
  fn now(&self) -> Arc<Batch> {
    let ring = self.inner.lock().unwrap_or_else(PoisonError::into_inner);

    ring
      .slots
      .get(ring.current)
      .map_or_else(|| Arc::new(Batch::default()), Arc::clone)
  }
}

#[pymethods]
impl PyBatch {
  /// An empty batch, to pass to `Frame.pack` as `out`.
  #[new]
  fn new() -> Self {
    Self::default()
  }

  /// The samples, `(rows, channels)` float32.
  #[getter]
  fn samples<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, f32>> {
    let batch = self.now();
    let width = batch.channels();

    array(py, &batch, |batch| Ok(batch.samples()), &[width])
  }

  /// Each epoch's first row, and the total rows at the end: `len(batch) + 1` values.
  #[getter]
  fn offsets<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u64>> {
    array(py, &self.now(), |batch| Ok(batch.offsets()), &[])
  }

  /// Each row's validity: 1, or 0 where it read zero because its source had a gap.
  #[getter]
  fn valid<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u8>> {
    array(py, &self.now(), |batch| Ok(batch.valid()), &[])
  }

  /// Each epoch's row in the epochs table.
  #[getter]
  fn epochs<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.now(), |batch| Ok(batch.epochs()), &[])
  }

  /// Each epoch's recording, as its position in the dataset index.
  #[getter]
  fn recordings<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.now(), |batch| Ok(batch.recordings()), &[])
  }

  /// Each epoch's subject, as a row of `Frame.subjects`, or `UNSET`.
  #[getter]
  fn subjects<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.now(), |batch| Ok(batch.subjects()), &[])
  }

  /// Each epoch's unit, as a row of `Masks.units`, or `UNSET` outside a fold.
  #[getter]
  fn units<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.now(), |batch| Ok(batch.units()), &[])
  }

  /// Each epoch's stimulus, as a row of the split's stimuli, or `UNSET` outside a fold.
  #[getter]
  fn stimuli<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.now(), |batch| Ok(batch.stimuli()), &[])
  }

  /// Each epoch's text, as a content id (`View.text` gives its words), or `thought_embeddings.ir.NO_TEXT`.
  #[getter]
  fn texts<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u64>> {
    array(py, &self.now(), |batch| Ok(batch.texts()), &[])
  }

  /// Each epoch's role in the frame's fold, as an index of `ROLES`, or `NO_ROLE`.
  #[getter]
  fn roles<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u8>> {
    array(py, &self.now(), |batch| Ok(batch.roles()), &[])
  }

  /// Values per row.
  #[getter]
  fn channels(&self) -> usize {
    self.now().channels()
  }

  /// The rows' rate, in Hz.
  #[getter]
  fn rate_hz(&self) -> f64 {
    self.now().rate_hz()
  }

  /// The basis of the fit the batch was packed with, or None without one.
  #[getter]
  fn basis(&self) -> Option<String> {
    self.now().basis().map(basis)
  }

  /// The number of epochs.
  ///
  /// Returns:
  ///     The count.
  fn __len__(&self) -> usize {
    self.now().len()
  }

  /// The batch as Python would describe it.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    let batch = self.now();

    format!(
      "Batch(epochs={}, rows={}, channels={}, roles={:?})",
      batch.len(),
      batch.rows(),
      batch.channels(),
      batch
        .roles()
        .iter()
        .filter_map(|&r| ROLE_NAMES.get(usize::from(r)))
        .collect::<std::collections::BTreeSet<_>>()
    )
  }
}
