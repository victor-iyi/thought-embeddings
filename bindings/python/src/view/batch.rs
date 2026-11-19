//! A packed batch as a Python class: [`PyBatch`] (`Batch`), and the ring of buffers it refills.

use std::sync::{Arc, Mutex, PoisonError};

use pyo3::prelude::*;
use the::view::{Batch, ViewError};

use super::array::{NdArray, array};
use super::frame::basis;
use super::tables::ROLE_NAMES;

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
  pub(super) inner: Mutex<Ring>,
}

// A training loop keeps the last step's arrays (a tensor made from them) while it packs the next, so a lone buffer
// would never be free to refill. Three let the step being read, the step being packed and one in flight to a device
// each have their own, and a loop that keeps nothing reuses the first.
/// The most buffers a batch keeps.
const RING: usize = 3;

/// A batch's buffers: a buffer is refilled only while no array of it is held.
#[derive(Default)]
pub(super) struct Ring {
  /// The buffers.
  slots: Vec<Arc<Batch>>,
  /// The one the batch shows.
  current: usize,
}

impl Ring {
  /// Packs with `fill` into the first buffer nothing else holds, else into a new one (replacing the oldest past
  /// [`RING`]); that buffer becomes the current one.
  pub(super) fn pack(&mut self, fill: impl FnOnce(&mut Batch) -> Result<(), ViewError>) -> Result<(), ViewError> {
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
