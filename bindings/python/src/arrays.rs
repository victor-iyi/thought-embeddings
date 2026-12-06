//! NumPy arrays into Rust vectors: integers range-checked, floats widened once, matrices with their shape.
//!
//! Shared by the view (epoch rows) and the verdict (readings, vectors, per-query values).
//!
//! Every input goes through the buffer protocol, so an array of any numeric dtype, a list or a tuple is accepted; a
//! value that cannot be held (a negative id, a float where integers are wanted) is refused by name.
//!
//! The other way, [`bytes_as`] hands held bytes out as an array of any dtype without a copy.

use std::convert::Infallible;
use std::sync::Arc;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice};

use crate::view::array;

/// `numpy.asarray(obj)`.
///
/// # Errors
///
/// Whatever NumPy raises for an object it cannot turn into an array.
fn as_array<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
  obj.py().import("numpy")?.getattr("asarray")?.call1((obj,))
}

/// `numpy.asarray(array, dtype=dtype)`: the array itself when it already has that dtype.
///
/// # Errors
///
/// Whatever NumPy raises for the cast.
fn cast<'py>(array: &Bound<'py, PyAny>, dtype: &str) -> PyResult<Bound<'py, PyAny>> {
  let py = array.py();
  let options = PyDict::new(py);

  options.set_item("dtype", dtype)?;

  py.import("numpy")?.getattr("asarray")?.call((array,), Some(&options))
}

/// The array's dtype kind (`'i'`, `'u'`, `'f'`, `'b'`, ...) and its name, for messages.
fn dtype_of(array: &Bound<'_, PyAny>) -> PyResult<(String, String)> {
  let dtype = array.getattr("dtype")?;

  Ok((dtype.getattr("kind")?.extract()?, dtype.str()?.to_string()))
}

/// A one-dimensional integer array (or sequence of ints) as `T`, range-checked.
///
/// # Errors
///
/// `TypeError` unless the values are integers (a boolean mask is refused: its meaning would be a guess); `ValueError` unless one-dimensional; `OverflowError` for a
/// value `T` cannot hold (a negative id, a subject code past `u32`).
pub(crate) fn ints<T>(py: Python<'_>, what: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<T>>
where
  T: TryFrom<u64> + TryFrom<i64>,
{
  let array = as_array(obj)?;
  let (kind, name) = dtype_of(&array)?;

  if array.getattr("ndim")?.extract::<usize>()? != 1 {
    return Err(PyValueError::new_err(format!("{what} must be one-dimensional")));
  }

  let overflow = |value: String| PyOverflowError::new_err(format!("{what}: {value} does not fit"));

  match kind.as_str() {
    "u" => PyBuffer::<u64>::get(&cast(&array, "uint64")?)?
      .to_vec(py)?
      .into_iter()
      .map(|value| T::try_from(value).map_err(|_| overflow(value.to_string())))
      .collect(),
    "i" => PyBuffer::<i64>::get(&cast(&array, "int64")?)?
      .to_vec(py)?
      .into_iter()
      .map(|value| T::try_from(value).map_err(|_| overflow(value.to_string())))
      .collect(),
    _ => Err(PyTypeError::new_err(format!(
      "{what} must hold integers, not dtype {name}"
    ))),
  }
}

/// The values `f32` widen to `f64` per step: with the output, the only extra memory alive is one slab of this many.
const WIDEN_SLAB: usize = 1 << 22;

/// A two-dimensional `f32` array widened to `f64` a slab of rows at a time, with its shape.
///
/// Reading the whole buffer first would hold the `f32` copy and the `f64` copy together; a slab keeps the transient
/// small, and the widening of each slab runs with the interpreter released.
///
/// # Errors
///
/// Whatever NumPy raises for a slice, or the buffer protocol for a buffer it cannot give.
fn widen_single(py: Python<'_>, array: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, Vec<usize>)> {
  let shape = PyBuffer::<f32>::get(array)?.shape().to_vec();
  let &[rows, width] = shape.as_slice() else {
    return Ok((Vec::new(), shape));
  };

  let slab_rows = (WIDEN_SLAB / width.max(1)).max(1);
  let mut values = Vec::with_capacity(rows * width);
  let mut start = 0;

  while start < rows {
    let end = (start + slab_rows).min(rows);
    let slab = array.get_item(PySlice::new(py, isize::try_from(start)?, isize::try_from(end)?, 1))?;
    let narrow = PyBuffer::<f32>::get(&slab)?.to_vec(py)?;

    py.detach(|| values.extend(narrow.iter().map(|&value| f64::from(value))));

    start = end;
  }

  Ok((values, shape))
}

/// A two-dimensional numeric array as `f64` values in row-major order, with its rows and its width.
///
/// An `f32` array is read as `f32` and widened once, slab by slab; any other numeric dtype is cast to `f64`.
///
/// # Errors
///
/// `TypeError` unless numeric; `ValueError` unless two-dimensional with at least one column.
pub(crate) fn matrix(py: Python<'_>, what: &str, obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, usize, usize)> {
  let array = as_array(obj)?;
  let (kind, name) = dtype_of(&array)?;

  if !matches!(kind.as_str(), "f" | "i" | "u" | "b") {
    return Err(PyTypeError::new_err(format!(
      "{what} must be numeric, not dtype {name}"
    )));
  }

  if array.getattr("ndim")?.extract::<usize>()? != 2 {
    return Err(PyValueError::new_err(format!(
      "{what} must be two-dimensional: one row per reading"
    )));
  }

  let single = kind == "f" && array.getattr("dtype")?.getattr("itemsize")?.extract::<usize>()? == 4;

  let (values, shape) = if single {
    widen_single(py, &array)?
  } else {
    let buffer = PyBuffer::<f64>::get(&cast(&array, "float64")?)?;
    let shape = buffer.shape().to_vec();

    (buffer.to_vec(py)?, shape)
  };

  match shape.as_slice() {
    &[rows, width] if width > 0 => Ok((values, rows, width)),
    _ => Err(PyValueError::new_err(format!("{what} needs at least one column"))),
  }
}

/// A one-dimensional numeric array (or sequence) as `f64`.
///
/// # Errors
///
/// `TypeError` unless numeric; `ValueError` unless one-dimensional.
pub(crate) fn floats(py: Python<'_>, what: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
  let array = as_array(obj)?;
  let (kind, name) = dtype_of(&array)?;

  if !matches!(kind.as_str(), "f" | "i" | "u" | "b") {
    return Err(PyTypeError::new_err(format!(
      "{what} must be numeric, not dtype {name}"
    )));
  }

  if array.getattr("ndim")?.extract::<usize>()? != 1 {
    return Err(PyValueError::new_err(format!("{what} must be one-dimensional")));
  }

  PyBuffer::<f64>::get(&cast(&array, "float64")?)?.to_vec(py)
}

/// Piece counts as `u16`, with the rows and the width of the table.
///
/// # Errors
///
/// `TypeError` unless integers; `ValueError` unless two-dimensional; `OverflowError` for a count past `u16`.
pub(crate) fn piece_table(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(Vec<u16>, usize, usize)> {
  let array = as_array(obj)?;

  if array.getattr("ndim")?.extract::<usize>()? != 2 {
    return Err(PyValueError::new_err(
      "pieces must be two-dimensional: one row per reading",
    ));
  }

  let shape: (usize, usize) = array.getattr("shape")?.extract()?;

  if shape.1 == 0 {
    return Err(PyValueError::new_err("pieces needs at least one column"));
  }

  let flat = array.call_method1("reshape", (-1,))?;

  Ok((ints(py, "pieces", &flat)?, shape.0, shape.1))
}

/// A read-only NumPy array over the bytes `project` borrows from `owner`, without a copy, seen as `dtype` in `shape`.
///
/// The bytes are exported as `uint8` (the exporter keeps `owner` alive and stays the base), then viewed as `dtype`
/// and reshaped; both steps share the memory and keep the array read-only. The bytes are read in the host's order.
///
/// # Errors
///
/// `project`'s error, and whatever NumPy raises when the bytes are not a whole number of `dtype` elements or do not
/// fill `shape`.
pub(crate) fn bytes_as<'py, O>(
  py: Python<'py>,
  owner: &Arc<O>,
  project: impl for<'a> FnOnce(&'a O) -> PyResult<&'a [u8]>,
  dtype: &str,
  shape: &[usize],
) -> PyResult<Bound<'py, PyAny>>
where
  O: Send + Sync + 'static,
{
  let Ok(bytes) = array(py, owner, project, &[])?.into_pyobject(py);

  bytes
    .call_method1("view", (dtype,))?
    .call_method1("reshape", (shape.to_vec(),))
}

/// `numpy.typing.NDArray[numpy.uint16]`, in a type hint.
const UINT16_ARRAY: PyStaticExpr = PyStaticExpr::Subscript {
  value: &PyStaticExpr::Attribute {
    value: &PyStaticExpr::Name { id: "numpy.typing" },
    attr: "NDArray",
  },
  slice: &PyStaticExpr::Attribute {
    value: &PyStaticExpr::Name { id: "numpy" },
    attr: "uint16",
  },
};

/// A `uint16` array made by [`bytes_as`], typed as such in the stubs: the type has no buffer element of its own.
pub(crate) struct Uint16Array<'py>(pub(crate) Bound<'py, PyAny>);

impl<'py> IntoPyObject<'py> for Uint16Array<'py> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = UINT16_ARRAY;

  fn into_pyobject(self, _: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(self.0)
  }
}
