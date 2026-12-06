//! Epoch rows read from a NumPy array or a sequence of ints.
//!
//! # Examples
//!
//! Shown in use by `tests/view/test_view.py::test_rows_are_taken_as_a_uint32_or_int64_array_or_any_ints`.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;

use crate::arrays::ints;

/// Epoch rows from a one-dimensional NumPy array of `uint32`, `int64` or `uint64` (read through the buffer protocol,
/// one copy), or from any sequence of ints.
///
/// # Errors
///
/// `TypeError` if `rows` is none of those; `OverflowError` if a value is not a `u32`.
pub(crate) fn rows_of(py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
  let narrow = |value: i128| {
    u32::try_from(value).map_err(|_| {
      PyOverflowError::new_err(format!(
        "epoch row {value} is out of range: rows run from 0 to {}",
        u32::MAX
      ))
    })
  };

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
