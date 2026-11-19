//! Zero-copy NumPy arrays over memory Rust owns: a mapped table, a fit's parameters, a packed batch.
//!
//! [`array`] wraps a slice in an exporter that implements Python's buffer protocol and keeps the slice's owner alive,
//! then hands it to `numpy.asarray`. The array is read-only and copies nothing; it keeps the owner alive for as long as
//! it, or any view of it, lives.

use std::any::Any;
use std::convert::Infallible;
use std::ffi::{CStr, c_int, c_void};
use std::marker::PhantomData;
use std::sync::Arc;

use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

/// `numpy`, in a type hint.
const NUMPY: PyStaticExpr = PyStaticExpr::Name { id: "numpy" };

// The module is named whole: the stub imports `NDArray` from it, where a `typing` attribute of `numpy` would be imported
// as a name `typing` and shadow the standard module.
/// `numpy.typing.NDArray`, in a type hint.
const NDARRAY: PyStaticExpr = PyStaticExpr::Attribute {
  value: &PyStaticExpr::Name { id: "numpy.typing" },
  attr: "NDArray",
};

/// `dict[str, object]`, in a type hint.
const RECORD: PyStaticExpr = PyStaticExpr::Subscript {
  value: &PyStaticExpr::Name { id: "dict" },
  slice: &PyStaticExpr::Tuple {
    elts: &[PyStaticExpr::Name { id: "str" }, PyStaticExpr::Name { id: "object" }],
  },
};

/// `list[dict[str, object]]`, in a type hint.
const RECORDS: PyStaticExpr = PyStaticExpr::Subscript {
  value: &PyStaticExpr::Name { id: "list" },
  slice: &RECORD,
};

/// A type a NumPy array can hold, by its buffer-protocol format code.
pub(crate) trait Element: Copy + Send + Sync + 'static {
  /// The `struct` format code of the type, in native byte order.
  const FORMAT: &'static CStr;
  /// `numpy.typing.NDArray[numpy.<dtype>]` for the type, in a type hint.
  const ARRAY: PyStaticExpr;
}

/// Implements [`Element`] for each `type => ("format", "numpy dtype")` pair.
macro_rules! element {
  ($($kind:ty => ($format:literal, $dtype:literal)),* $(,)?) => {
    $(impl Element for $kind {
      const FORMAT: &'static CStr = $format;
      const ARRAY: PyStaticExpr = PyStaticExpr::Subscript {
        value: &NDARRAY,
        slice: &PyStaticExpr::Attribute { value: &NUMPY, attr: $dtype },
      };
    })*
  };
}

element!(
  f32 => (c"f", "float32"),
  f64 => (c"d", "float64"),
  u8 => (c"B", "uint8"),
  u32 => (c"I", "uint32"),
  u64 => (c"Q", "uint64"),
  i64 => (c"q", "int64"),
);

/// A NumPy array of `T`, typed as such in the stubs: what every array-returning method returns.
pub(crate) struct NdArray<'py, T>(Bound<'py, PyAny>, PhantomData<T>);

impl<'py, T: Element> IntoPyObject<'py> for NdArray<'py, T> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = T::ARRAY;

  fn into_pyobject(self, _: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(self.0)
  }
}

/// A record (a serialised Rust value) as a `dict`, typed `dict[str, object]` in the stubs.
pub(crate) struct Record<'py>(pub(crate) Bound<'py, PyAny>);

impl<'py> IntoPyObject<'py> for Record<'py> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = RECORD;

  fn into_pyobject(self, _: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(self.0)
  }
}

/// Records as a `list` of `dict`s, typed `list[dict[str, object]]` in the stubs.
pub(crate) struct Records<'py>(pub(crate) Bound<'py, PyAny>);

impl<'py> IntoPyObject<'py> for Records<'py> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = RECORDS;

  fn into_pyobject(self, _: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(self.0)
  }
}

/// A read-only buffer over memory an owner keeps alive: what `numpy.asarray` reads without copying.
///
/// Not for direct use: every array of the package comes back as a NumPy array whose base is one of these.
#[pyclass(name = "_Buffer", module = "thought_embeddings.view", frozen)]
pub(crate) struct Exported {
  /// What keeps the memory alive: held, never read.
  #[expect(
    dead_code,
    reason = "held so the exported memory outlives every view of it; never read"
  )]
  owner: Arc<dyn Any + Send + Sync>,
  /// The first byte, as an address.
  address: usize,
  /// The length in bytes.
  bytes: usize,
  /// Bytes per element.
  itemsize: isize,
  /// The element's format code.
  format: &'static CStr,
  /// The array's shape.
  shape: Vec<isize>,
  /// The array's strides in bytes, C order.
  strides: Vec<isize>,
}

#[pymethods]
impl Exported {
  /// Exports the buffer, read-only.
  ///
  /// Raises:
  ///     BufferError: A writable buffer was asked for.
  // SAFETY: CPython calls this with `view` pointing to a `Py_buffer` it owns, for us to fill. Every pointer stored in
  // it stays valid while `view.obj` (a new reference to this exporter) lives: `buf` points into memory that `owner`
  // keeps alive and never mutates (see `array`), and `shape`, `strides` and `format` point into this frozen object or
  // a static.
  unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut pyo3::ffi::Py_buffer, flags: c_int) -> PyResult<()> {
    if view.is_null() {
      return Err(PyBufferError::new_err("no buffer to fill"));
    }

    if flags & pyo3::ffi::PyBUF_WRITABLE == pyo3::ffi::PyBUF_WRITABLE {
      return Err(PyBufferError::new_err(
        "the array is read-only: it is a view of memory Rust owns",
      ));
    }

    // Everything is read from the exporter before its reference moves into `view.obj`; the pointers point into the
    // object itself, which that reference keeps alive.
    let this = slf.get();
    let format = if flags & pyo3::ffi::PyBUF_FORMAT == pyo3::ffi::PyBUF_FORMAT {
      this.format.as_ptr().cast_mut()
    } else {
      std::ptr::null_mut()
    };

    let shape = if flags & pyo3::ffi::PyBUF_ND == pyo3::ffi::PyBUF_ND {
      this.shape.as_ptr().cast_mut()
    } else {
      std::ptr::null_mut()
    };

    let strides = if flags & pyo3::ffi::PyBUF_STRIDES == pyo3::ffi::PyBUF_STRIDES {
      this.strides.as_ptr().cast_mut()
    } else {
      std::ptr::null_mut()
    };

    let (address, len, itemsize) = (
      this.address,
      isize::try_from(this.bytes).unwrap_or(isize::MAX),
      this.itemsize,
    );
    // A consumer that asks for no shape reads the buffer as bytes, as `PyBuffer_FillInfo` describes it.
    let (ndim, itemsize) = if flags & pyo3::ffi::PyBUF_ND == pyo3::ffi::PyBUF_ND {
      (c_int::try_from(this.shape.len()).unwrap_or(0), itemsize)
    } else {
      (1, 1)
    };

    // SAFETY: `view` is non-null and points to a `Py_buffer` CPython handed us to fill (see above). `obj` takes the
    // strong reference `slf` holds, which CPython releases when the buffer is released.
    unsafe {
      (*view).obj = slf.into_any().into_ptr();
      (*view).buf = address as *mut c_void;
      (*view).len = len;
      (*view).readonly = 1;
      (*view).itemsize = itemsize;
      (*view).format = format;
      (*view).ndim = ndim;
      (*view).shape = shape;
      (*view).strides = strides;
      (*view).suboffsets = std::ptr::null_mut();
      (*view).internal = std::ptr::null_mut();
    }

    Ok(())
  }
}

// NumPy's `asarray`, looked up on first use and kept: a handle to a function, not a cache of results.
/// `numpy.asarray`, once imported.
static ASARRAY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// A read-only NumPy array over the slice `project` borrows from `owner`, without a copy: `(len / rest, *trailing)`,
/// `rest` being the product of `trailing`, or one-dimensional when `trailing` is empty.
///
/// The slice is borrowed from `owner` itself, so it lies in memory the owner holds (a heap buffer or a map) and stays
/// where it is while the owner lives: an `Arc` hands out no `&mut`, and nothing exported here is behind a lock.
///
/// # Errors
///
/// `project`'s error; `ValueError` if `trailing` does not divide the slice's length; whatever `numpy.asarray` raises.
pub(crate) fn array<'py, O, T>(
  py: Python<'py>,
  owner: &Arc<O>,
  project: impl for<'a> FnOnce(&'a O) -> PyResult<&'a [T]>,
  trailing: &[usize],
) -> PyResult<NdArray<'py, T>>
where
  O: Send + Sync + 'static,
  T: Element,
{
  let data = project(owner)?;
  let rest: usize = trailing.iter().product();

  let shape: Vec<usize> = if trailing.is_empty() {
    vec![data.len()]
  } else if rest > 0 && data.len().is_multiple_of(rest) {
    std::iter::once(data.len() / rest)
      .chain(trailing.iter().copied())
      .collect()
  } else if data.is_empty() {
    std::iter::once(0).chain(trailing.iter().copied()).collect()
  } else {
    return Err(PyValueError::new_err(format!(
      "{} elements are not rows of shape {trailing:?}",
      data.len()
    )));
  };

  export(py, owner, data, &shape)
}

/// A read-only NumPy array over the slice `project` borrows from `owner`, without a copy, of exactly `shape`.
///
/// Unlike [`array`], no dimension is inferred, so a shape with a zero dimension anywhere keeps every other one.
///
/// # Errors
///
/// `project`'s error; `ValueError` if the product of `shape` is not the slice's length; whatever `numpy.asarray`
/// raises.
pub(crate) fn array_shaped<'py, O, T>(
  py: Python<'py>,
  owner: &Arc<O>,
  project: impl for<'a> FnOnce(&'a O) -> PyResult<&'a [T]>,
  shape: &[usize],
) -> PyResult<NdArray<'py, T>>
where
  O: Send + Sync + 'static,
  T: Element,
{
  let data = project(owner)?;

  if shape.iter().try_fold(1_usize, |product, &dim| product.checked_mul(dim)) != Some(data.len()) {
    return Err(PyValueError::new_err(format!(
      "{} elements do not make an array of shape {shape:?}",
      data.len()
    )));
  }

  export(py, owner, data, shape)
}

/// `data`, which `owner` holds, as a read-only NumPy array of `shape` in C order.
///
/// # Errors
///
/// Whatever `numpy.asarray` raises.
fn export<'py, O, T>(py: Python<'py>, owner: &Arc<O>, data: &[T], shape: &[usize]) -> PyResult<NdArray<'py, T>>
where
  O: Send + Sync + 'static,
  T: Element,
{
  let itemsize = std::mem::size_of::<T>();
  let mut strides = vec![0_isize; shape.len()];
  let mut stride = itemsize;

  for (at, &dim) in shape.iter().enumerate().rev() {
    strides[at] = isize::try_from(stride).unwrap_or(isize::MAX);
    stride = stride.saturating_mul(dim.max(1));
  }

  let exported = Exported {
    owner: Arc::clone(owner) as Arc<dyn Any + Send + Sync>,
    address: data.as_ptr() as usize,
    bytes: std::mem::size_of_val(data),
    itemsize: isize::try_from(itemsize).unwrap_or(isize::MAX),
    format: T::FORMAT,
    shape: shape
      .iter()
      .map(|&dim| isize::try_from(dim).unwrap_or(isize::MAX))
      .collect(),
    strides,
  };

  let asarray = ASARRAY.get_or_try_init(py, || py.import("numpy")?.getattr("asarray").map(Bound::unbind))?;
  let array = asarray.bind(py).call1((Bound::new(py, exported)?,))?;

  Ok(NdArray(array, PhantomData))
}

/// Rows of a fixed width as one `(rows, W)` array.
///
/// # Errors
///
/// As [`array`].
pub(crate) fn table<'py, O, T, const W: usize>(
  py: Python<'py>,
  owner: &Arc<O>,
  project: impl for<'a> FnOnce(&'a O) -> &'a [[T; W]],
) -> PyResult<NdArray<'py, T>>
where
  O: Send + Sync + 'static,
  T: Element,
{
  array(py, owner, |owner| Ok(project(owner).as_flattened()), &[W])
}
