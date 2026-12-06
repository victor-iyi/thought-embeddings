//! [`PyEpochs`] (`Epochs`): the epochs of an anchor kind, and the parallel gather of their segments.
//!
//! # Examples
//!
//! Shown in use by `tests/view/test_view.py::test_an_epochs_samples_are_the_rows_its_segments_name`.

use std::sync::Arc;

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use the::store::Outcome;
use the::view::Epochs;

use super::short;
use crate::choice::Choice;
use crate::convert::{plain, repr};
use crate::view::array::{NdArray, array, table};
use crate::view::frame::rows_of;
use crate::view::to_py_view;
use crate::view::{EpochReportsHint, EpochSpecHint, Typed};

/// One dataset's epochs: which rows of a stream each anchor event contributes, as tables that index THE-IR.
///
/// An epoch is named by its row of `table`, which lists every recording of the dataset whether the view selects it or
/// not; `len()` and the indexes `row` takes count the selected recordings' epochs only.
///
/// Example:
///     >>> epochs = view.epochs('trial', 'eeg')
///     >>> segments = epochs.samples(epochs.row(0))
///     >>> segments[0].shape
///     (500, 64)
#[pyclass(name = "Epochs", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyEpochs {
  /// The Rust epochs.
  pub(crate) inner: Arc<Epochs>,
}

impl From<Epochs> for PyEpochs {
  /// The Python class of a epochs view just built.
  ///
  /// # Examples
  ///
  /// Shown through `View.epochs`, which returns the view it built as this class.
  fn from(epochs: Epochs) -> Self {
    Self {
      inner: Arc::new(epochs),
    }
  }
}

#[pymethods]
impl PyEpochs {
  /// The epochs as Python would describe them: the dataset index, how many, and which artifact.
  ///
  /// Returns:
  ///     The text, with the first eight characters of each key.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Epochs(dataset={}, epochs={}, key={}, outcome={})",
      repr(py, short(&self.inner.dataset().to_hex()))?,
      self.inner.len(),
      repr(py, short(&self.inner.key().to_hex()))?,
      repr(py, self.inner.outcome().name())?
    ))
  }

  /// The artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key().to_hex()
  }

  /// The key of the dataset index the epochs were made over.
  #[getter]
  fn dataset(&self) -> String {
    self.inner.dataset().to_hex()
  }

  /// Whether this call built the artifact (`'created'`) or found it (`'hit'`).
  #[getter]
  fn outcome(&self) -> Choice<Outcome> {
    Choice(self.inner.outcome())
  }

  /// The spec the epochs were made from: anchor, stream, window, policy and containment.
  #[getter]
  fn spec<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, EpochSpecHint>> {
    plain(py, self.inner.spec()).map(Typed::new)
  }

  /// Every recording's epoch rows, `(epochs, len(EPOCH_COLUMNS))` int64: recording, group, first, count, rows.
  #[getter]
  fn table<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Epochs::table)
  }

  /// Every recording's segment rows, `(segments, len(SEGMENT_COLUMNS))` int64: event, span, part, start, rows.
  #[getter]
  fn segments<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Epochs::segments)
  }

  /// Each selected recording's report: what building its epochs kept and refused.
  #[getter]
  fn reports<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, EpochReportsHint>> {
    let reports: Vec<_> = self
      .inner
      .recordings()
      .iter()
      .map(|recording| recording.report().clone())
      .collect();

    plain(py, &reports).map(Typed::new)
  }

  /// The row of `table` holding the view's epoch `index`.
  ///
  /// Args:
  ///     index: The epoch's place among the selected recordings' epochs.
  ///
  /// Returns:
  ///     The row, or None past the end.
  fn row(&self, index: usize) -> Option<usize> {
    self.inner.row(index)
  }

  /// The view's index of the epoch at row `row` of `table`: the inverse of `row`.
  ///
  /// Args:
  ///     row: A row of `table`.
  ///
  /// Returns:
  ///     The index, or None for a row of a recording the view does not select.
  fn index_of(&self, row: usize) -> Option<usize> {
    self.inner.index_of(row)
  }

  /// One epoch's samples, segment by segment, each `(rows, channels)` float32 straight from the mapped part.
  ///
  /// Args:
  ///     row: The epoch's row of `table`.
  ///
  /// Returns:
  ///     One read-only array per segment: one, or several under the `concat` policy.
  ///
  /// Raises:
  ///     IndexError: The row is past the table or of a recording the view does not select.
  #[pyo3(signature = (row))]
  fn samples<'py>(&self, py: Python<'py>, row: usize) -> PyResult<Vec<NdArray<'py, f32>>> {
    let (recording, epoch) = self
      .inner
      .at_row(row)
      .ok_or_else(|| PyIndexError::new_err(format!("epoch row {row} is not in the view")))?;

    let (channels, count) = (recording.channels(), recording.segments_of(epoch).len());

    (0..count)
      .map(|at| {
        array(
          py,
          &self.inner,
          |epochs| {
            let (recording, epoch) = epochs
              .at_row(row)
              .ok_or_else(|| PyIndexError::new_err(format!("epoch row {row} is not in the view")))?;

            recording.samples(&recording.segments_of(epoch)[at]).map_err(to_py_view)
          },
          &[channels],
        )
      })
      .collect()
  }

  /// Several epochs' samples, end to end, in one call and one copy.
  ///
  /// Unlike `samples`, which maps the part without a copy, this copies every segment of every row (several under the
  /// `concat` policy) into one new array, on all cores.
  ///
  /// Args:
  ///     rows: The epochs, as rows of `table`: a `uint32`, `int64` or `uint64` array, or any ints.
  ///
  /// Returns:
  ///     `(samples, offsets)`: `samples` is `(rows, channels)` float32 and `offsets` has `len(rows) + 1` entries, so
  ///     epoch `i` is `samples[offsets[i]:offsets[i + 1]]`.
  ///
  /// Raises:
  ///     IndexError: A row is past the table or of a recording the view does not select; the lowest is named.
  ///     ValueError: The rows' recordings do not all have the same number of channels.
  #[pyo3(signature = (rows))]
  fn samples_many<'py>(
    &self,
    py: Python<'py>,
    rows: &Bound<'_, PyAny>,
  ) -> PyResult<(NdArray<'py, f32>, NdArray<'py, u64>)> {
    // An empty list is a float array to NumPy, which `rows_of` refuses as not integers; no rows is no samples.
    let rows = if rows.len().is_ok_and(|len| len == 0) {
      Vec::new()
    } else {
      rows_of(py, rows)?
    };
    let epochs = Arc::clone(&self.inner);

    let (samples, offsets, channels) = py.detach(move || gather(&epochs, &rows))?;

    Ok((
      array(py, &Arc::new(samples), |values| Ok(values.as_slice()), &[channels])?,
      array(py, &Arc::new(offsets), |values| Ok(values.as_slice()), &[])?,
    ))
  }

  /// The number of epochs over the selected recordings.
  ///
  /// Returns:
  ///     The count.
  fn __len__(&self) -> usize {
    self.inner.len()
  }
}

/// One epoch's recording width and the slices of its segments.
type Located<'a> = (usize, Vec<&'a [f32]>);

/// Every segment of `rows`' epochs copied end to end: the samples, each epoch's first row and the channel count.
///
/// Each row's segments are located once, in parallel; the copy then runs in parallel into one buffer.
///
/// # Errors
///
/// `IndexError` for the lowest row not in the view or whose samples do not read; `ValueError` when the rows'
/// recordings differ in channel count.
fn gather(epochs: &Epochs, rows: &[u32]) -> PyResult<(Vec<f32>, Vec<u64>, usize)> {
  let found: Vec<PyResult<Located<'_>>> = rows
    .par_iter()
    .map(|&row| {
      let (recording, epoch) = epochs
        .at_row(row as usize)
        .ok_or_else(|| PyIndexError::new_err(format!("epoch row {row} is not in the view")))?;

      let segments = recording
        .segments_of(epoch)
        .iter()
        .map(|segment| recording.samples(segment).map_err(to_py_view))
        .collect::<PyResult<Vec<&[f32]>>>()?;

      Ok((recording.channels(), segments))
    })
    .collect();

  let found = found.into_iter().collect::<PyResult<Vec<_>>>()?;
  let channels = found.first().map_or(0, |(channels, _)| *channels);

  if found.iter().any(|(width, _)| *width != channels) {
    return Err(PyValueError::new_err(
      "the rows' recordings have different channel counts",
    ));
  }

  let mut offsets = Vec::with_capacity(found.len() + 1);
  let mut total = 0_usize;

  for (_, segments) in &found {
    offsets.push(u64::try_from(total / channels.max(1))?);
    total += segments.iter().map(|segment| segment.len()).sum::<usize>();
  }

  offsets.push(u64::try_from(total / channels.max(1))?);

  let mut samples = vec![0.0_f32; total];
  let mut rest = samples.as_mut_slice();
  let mut places: Vec<&mut [f32]> = Vec::with_capacity(found.len());

  for (_, segments) in &found {
    let (place, tail) = rest.split_at_mut(segments.iter().map(|segment| segment.len()).sum());

    places.push(place);
    rest = tail;
  }

  places
    .par_iter_mut()
    .zip(found.par_iter())
    .for_each(|(place, (_, segments))| {
      let mut at = 0;

      for segment in segments {
        place[at..at + segment.len()].copy_from_slice(segment);
        at += segment.len();
      }
    });

  Ok((samples, offsets, channels))
}
