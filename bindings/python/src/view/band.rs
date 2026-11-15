//! Band power as a Python class: [`PyBandPower`] (`BandPower`), and [`band_power`], which `Frame.band_power` calls.

use std::sync::Arc;

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use the::view::{Band, BandPower, Bands, Frame, Measure};

use super::array::{NdArray, Record, array};
use super::frame::rows_of;
use super::tables::{outcome, record};
use super::{parse, to_py_view};
use crate::convert::repr;

/// A frame's band power: each epoch's mean envelope (or its square) per channel and band.
///
/// A value is NaN for an epoch with a gap in any row, one with no row, and a channel marked bad.
///
/// Example:
///     >>> power = frame.band_power()
///     >>> power.values.shape == (len(frame.all), len(frame.channels), 5)
///     True
#[pyclass(name = "BandPower", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyBandPower {
  /// The Rust band power.
  inner: Arc<BandPower>,
}

#[pymethods]
impl PyBandPower {
  /// The band power as Python would describe it: the bands and which artifact.
  ///
  /// Returns:
  ///     The text, with the first eight characters of the key.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    let key = self.inner.key().to_hex();

    Ok(format!(
      "BandPower(bands={}, key={}, outcome={})",
      repr(py, self.bands())?,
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

  /// The bands' names, in order.
  #[getter]
  fn bands(&self) -> Vec<String> {
    self
      .inner
      .report()
      .bands
      .bands()
      .iter()
      .map(|band| band.name.clone())
      .collect()
  }

  /// What it holds besides its values: bands, channels, rate, and epochs left NaN.
  #[getter]
  fn report<'py>(&self, py: Python<'py>) -> PyResult<Record<'py>> {
    record(py, self.inner.report()).map(Record)
  }

  /// The epochs measured, as rows of the epochs table, rising: the frame's epochs.
  #[getter]
  fn rows<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.inner, |power| Ok(power.rows()), &[])
  }

  /// Every value, `(epochs, channels, bands)` float32, in the order of `rows`.
  #[getter]
  fn values<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, f32>> {
    let report = self.inner.report();
    let trailing = [report.channels.len(), report.bands.bands().len()];

    array(py, &self.inner, |power| Ok(power.values()), &trailing)
  }

  /// The values of some epochs, in the order given: what a batch is given beside its samples.
  ///
  /// Args:
  ///     rows: The epochs, as rows of the epochs table: a `uint32` or `int64` array, or any ints (`Batch.epochs`).
  ///
  /// Returns:
  ///     `(len(rows), channels, bands)` float32, a new array.
  ///
  /// Raises:
  ///     ViewError: A row is not in the band power's frame.
  fn take<'py>(&self, py: Python<'py>, rows: &Bound<'_, PyAny>) -> PyResult<NdArray<'py, f32>> {
    let rows = rows_of(py, rows)?;
    let power = Arc::clone(&self.inner);
    let mut gathered = Vec::new();

    py.detach(|| power.gather(&rows, &mut gathered)).map_err(to_py_view)?;

    let report = self.inner.report();
    let trailing = [report.channels.len(), report.bands.bands().len()];

    array(py, &Arc::new(gathered), |values| Ok(values.as_slice()), &trailing)
  }

  /// One epoch's values, `(channels, bands)`, without a copy.
  ///
  /// Args:
  ///     row: The epoch's row of the epochs table.
  ///
  /// Returns:
  ///     The values.
  ///
  /// Raises:
  ///     IndexError: The frame does not hold the epoch.
  fn of<'py>(&self, py: Python<'py>, row: u32) -> PyResult<NdArray<'py, f32>> {
    let width = self.inner.report().bands.bands().len();

    array(
      py,
      &self.inner,
      |power| {
        power
          .of(row)
          .ok_or_else(|| PyIndexError::new_err(format!("epoch row {row} is not in the frame")))
      },
      &[width],
    )
  }
}

/// The band power `frame` asked for, as `Frame.band_power` takes its arguments.
///
/// # Errors
///
/// `ValueError` for no band or an unknown measure; `ViewError` as the view refuses or fails.
pub(crate) fn band_power(
  py: Python<'_>,
  frame: &Arc<Frame>,
  bands: Option<Vec<(String, f64, f64)>>,
  measure: &str,
  transition: f64,
) -> PyResult<PyBandPower> {
  let spec = match bands {
    None => Bands::classic(),
    Some(list) if list.is_empty() => return Err(PyValueError::new_err("give at least one band")),
    Some(list) => Bands::new(
      list
        .into_iter()
        .map(|(name, low, high)| Band::new(name, low, high))
        .collect(),
    ),
  }
  .measure(parse::<Measure>("measure", measure, &["amplitude", "power"])?)
  .transition(transition);

  let frame = Arc::clone(frame);
  let power = py.detach(move || frame.band_power(&spec)).map_err(to_py_view)?;

  Ok(PyBandPower { inner: Arc::new(power) })
}
