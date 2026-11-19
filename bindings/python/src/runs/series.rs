//! [`PySeries`]: one training scalar over a run, as read-only arrays over memory the extension owns.

use std::sync::Arc;

use pyo3::prelude::*;
use the::runs::RunReader;
use the::runs::event::{Event, ScalarName};
use the::runs::reader::Source;

use crate::convert;
use crate::view::{NdArray, array};

/// The points of one scalar, column by column.
struct Points {
  /// The scalar's name.
  name: String,
  /// The units done at each point.
  units: Vec<u64>,
  /// When each point was written, in Unix seconds.
  seconds: Vec<f64>,
  /// The values; NaN where the run wrote a non-finite one.
  values: Vec<f64>,
  /// 1 where the point was read from a sealed segment or the record, 0 from the live journal.
  sealed: Vec<u8>,
}

/// One training scalar over a run: its points' units, times and values, the redone (lost) points left out.
///
/// The arrays are read-only views over memory the extension owns, made without a copy.
///
/// Example:
///     >>> series = run.series('loss/total')
///     >>> len(series) == len(series.values)
///     True
#[pyclass(name = "Series", module = "thought_embeddings.runs", frozen)]
pub(crate) struct PySeries {
  /// The points.
  inner: Arc<Points>,
}

impl PySeries {
  /// The points of `name` in `reader`'s lines, in sequence order, the lost ones left out.
  pub(crate) fn of(reader: &RunReader, name: &ScalarName) -> Self {
    let mut points = Points {
      name: name.as_str().to_owned(),
      units: Vec::new(),
      seconds: Vec::new(),
      values: Vec::new(),
      sealed: Vec::new(),
    };

    for line in reader.lines().iter().filter(|line| !line.lost) {
      let Event::Scalars { v, .. } = &line.line.event else {
        continue;
      };
      let Some(value) = v.get(name) else {
        continue;
      };

      points.units.push(line.line.u);
      points.seconds.push(line.line.t);
      points.values.push(*value);
      points.sealed.push(u8::from(matches!(line.source, Source::Artifact(_))));
    }

    Self {
      inner: Arc::new(points),
    }
  }
}

#[pymethods]
impl PySeries {
  /// The scalar's name.
  #[getter]
  fn name(&self) -> String {
    self.inner.name.clone()
  }

  /// The units done at each point.
  #[getter]
  fn units<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u64>> {
    array(py, &self.inner, |points| Ok(points.units.as_slice()), &[])
  }

  /// When each point was written, in Unix seconds.
  #[getter]
  fn seconds<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, f64>> {
    array(py, &self.inner, |points| Ok(points.seconds.as_slice()), &[])
  }

  /// The values; NaN where the run wrote a non-finite one.
  #[getter]
  fn values<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, f64>> {
    array(py, &self.inner, |points| Ok(points.values.as_slice()), &[])
  }

  /// 1 where the point was read from a sealed segment or the record, 0 from the live journal.
  #[getter]
  fn sealed<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u8>> {
    array(py, &self.inner, |points| Ok(points.sealed.as_slice()), &[])
  }

  /// How many points there are.
  ///
  /// Returns:
  ///     The count.
  fn __len__(&self) -> usize {
    self.inner.units.len()
  }

  /// The series as Python would spell a summary of it.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> run.series('loss/total')
  ///     Series(name='loss/total', points=...)
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Series(name={}, points={})",
      convert::repr(py, &self.inner.name)?,
      self.inner.units.len()
    ))
  }
}
