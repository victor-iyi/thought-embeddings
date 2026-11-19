//! `Weights`: a weight file read whole, its tensors copied out by name as read-only arrays.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use the::formats::{Dtype, FormatKind, TensorView, bpk, digest, inspect_bytes, onnx, safetensors};
use the::nn::weights::Format;

use super::{refuse, to_py_weights};
use crate::view::{NdArray, array_shaped};

/// Hands `values` to Python as a read-only array of exactly `shape`.
///
/// A macro, not a function, because the element trait belongs to the view module and is named by no one else.
macro_rules! owned {
  ($py:expr, $values:expr, $shape:expr) => {{
    let values = Arc::new($values);
    let made: NdArray<'_, _> = array_shaped($py, &values, |values| Ok(values.as_slice()), $shape)?;

    made.into_pyobject($py).map_err(|never| match never {})
  }};
}

/// One tensor's values, widened to a type an array holds.
enum Values {
  /// `f32`, and the 16-bit floats widened to it.
  F32(Vec<f32>),
  /// `f64`.
  F64(Vec<f64>),
  /// `i64`, and the narrower signed integers widened to it.
  I64(Vec<i64>),
  /// `u8` and booleans.
  U8(Vec<u8>),
}

impl Values {
  /// The values of a tensor of `dtype` whose little-endian bytes are `data`.
  fn of(dtype: Dtype, data: &[u8]) -> Self {
    match dtype {
      Dtype::F32 => Self::F32(as_f32(data)),
      Dtype::F16 => Self::F32(as_f32_from(data, half)),
      Dtype::Bf16 => Self::F32(as_f32_from(data, bfloat)),
      Dtype::F64 => Self::F64(data.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect()),
      Dtype::I64 => Self::I64(data.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect()),
      Dtype::I32 => Self::I64(
        data
          .as_chunks::<4>()
          .0
          .iter()
          .map(|c| i64::from(i32::from_le_bytes(*c)))
          .collect(),
      ),
      Dtype::I16 => Self::I64(
        data
          .as_chunks::<2>()
          .0
          .iter()
          .map(|c| i64::from(i16::from_le_bytes(*c)))
          .collect(),
      ),
      Dtype::I8 => Self::I64(data.iter().map(|&byte| i64::from(byte.cast_signed())).collect()),
      Dtype::U8 | Dtype::Bool => Self::U8(data.to_vec()),
    }
  }
}

/// Where one tensor lies in the file.
struct Entry {
  /// Its path, such as `encoder.layers.0.norm.weight`.
  name: String,
  /// Its element type.
  dtype: Dtype,
  /// Its dimensions, outermost first.
  shape: Vec<u64>,
  /// The first byte of its data.
  start: usize,
  /// One past its last byte.
  end: usize,
}

/// A weight file's bytes and the index of its tensors.
struct Held {
  /// The file.
  path: PathBuf,
  /// Its container's name.
  format: &'static str,
  /// The file's bytes.
  bytes: Vec<u8>,
  /// The tensors, in file order.
  tensors: Vec<Entry>,
  /// Each tensor's place in `tensors`, by name.
  by_name: HashMap<String, usize>,
  /// The weights digest, computed on first use.
  digest: OnceLock<String>,
}

impl Held {
  /// The tensor called `name`.
  ///
  /// # Errors
  ///
  /// `KeyError` naming the tensor.
  fn entry(&self, name: &str) -> PyResult<&Entry> {
    self
      .by_name
      .get(name)
      .and_then(|&at| self.tensors.get(at))
      .ok_or_else(|| PyKeyError::new_err(format!("the file has no tensor {name:?}")))
  }

  /// The tensor's bytes, as written in the file.
  fn data(&self, entry: &Entry) -> &[u8] {
    self.bytes.get(entry.start..entry.end).unwrap_or_default()
  }
}

/// A weight file's tensors, readable by name.
///
/// `tensor` copies one tensor out of the file into an array of its own, read-only: `float32`, `float64`, `int64` or
/// `uint8`, the narrower and wider types widened to the nearest of these (`float16` and `bfloat16` to `float32`,
/// `int8`, `int16` and `int32` to `int64`, a boolean to `uint8`).
///
/// Example:
///     >>> weights = weights.load('model.safetensors')
///     >>> weights.tensor(weights.names[0]).flags.writeable
///     False
#[pyclass(name = "Weights", module = "thought_embeddings.weights", frozen)]
pub(crate) struct PyWeights {
  /// The file and its index.
  inner: Arc<Held>,
}

#[pymethods]
impl PyWeights {
  /// The file's path.
  #[getter]
  fn path(&self) -> PathBuf {
    self.inner.path.clone()
  }

  /// The container: `bpk`, `safetensors` or `onnx`.
  #[getter]
  fn format(&self) -> &'static str {
    self.inner.format
  }

  /// Every tensor's name, in file order.
  #[getter]
  fn names(&self) -> Vec<String> {
    self.inner.tensors.iter().map(|tensor| tensor.name.clone()).collect()
  }

  /// BLAKE3 over the tensors, as 64 hex characters: BLAKE3 of the sorted names, types, shapes and bytes.
  ///
  /// It names the weights whatever container holds them: the same tensors saved in two containers have one digest.
  #[getter]
  fn digest(&self, py: Python<'_>) -> String {
    let held = Arc::clone(&self.inner);

    // Hashes every tensor's bytes on first use: a pass over the whole file, with the interpreter released.
    py.detach(move || {
      held
        .digest
        .get_or_init(|| {
          let views = held.tensors.iter().map(|tensor| TensorView {
            name: &tensor.name,
            dtype: tensor.dtype,
            shape: &tensor.shape,
            bytes: held.data(tensor),
          });

          digest::tensors(views).to_hex()
        })
        .clone()
    })
  }

  /// One tensor's shape.
  ///
  /// Args:
  ///     name: The tensor's name.
  ///
  /// Returns:
  ///     The dimensions, outermost first; empty for a scalar.
  ///
  /// Raises:
  ///     KeyError: The file has no such tensor.
  fn shape(&self, name: &str) -> PyResult<Vec<u64>> {
    Ok(self.inner.entry(name)?.shape.clone())
  }

  /// One tensor's element type, as the file stores it.
  ///
  /// Args:
  ///     name: The tensor's name.
  ///
  /// Returns:
  ///     The type's lowercase name, such as `f32` or `bf16`.
  ///
  /// Raises:
  ///     KeyError: The file has no such tensor.
  fn dtype(&self, name: &str) -> PyResult<&'static str> {
    Ok(self.inner.entry(name)?.dtype.name())
  }

  /// One tensor, copied out of the file.
  ///
  /// Args:
  ///     name: The tensor's name, as `names` lists it.
  ///
  /// Returns:
  ///     The values, read-only, in the tensor's shape; a scalar comes back as one element.
  ///
  /// Raises:
  ///     KeyError: The file has no such tensor.
  #[pyo3(signature = (name) -> "numpy.typing.NDArray[numpy.float32 | numpy.float64 | numpy.int64 | numpy.uint8]")]
  fn tensor<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let entry = self.inner.entry(name)?;
    let dtype = entry.dtype;
    // A scalar comes back as one element, as the docstring says.
    let shape: Vec<usize> = match entry.shape.as_slice() {
      [] => vec![1],
      dims => dims
        .iter()
        .map(|&dim| usize::try_from(dim).unwrap_or(usize::MAX))
        .collect(),
    };

    let (held, bytes) = (Arc::clone(&self.inner), entry.start..entry.end);
    let values = py.detach(move || Values::of(dtype, held.bytes.get(bytes).unwrap_or_default()));

    match values {
      Values::F32(values) => owned!(py, values, &shape),
      Values::F64(values) => owned!(py, values, &shape),
      Values::I64(values) => owned!(py, values, &shape),
      Values::U8(values) => owned!(py, values, &shape),
    }
  }

  /// The number of tensors.
  fn __len__(&self) -> usize {
    self.inner.tensors.len()
  }

  /// Whether the file has a tensor of this name.
  fn __contains__(&self, name: &str) -> bool {
    self.inner.by_name.contains_key(name)
  }

  /// The weights as Python would spell a constructor call: the format and the number of tensors.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "Weights(format={:?}, tensors={})",
      self.inner.format,
      self.inner.tensors.len()
    )
  }
}

/// Little-endian `f32`s.
fn as_f32(data: &[u8]) -> Vec<f32> {
  data
    .as_chunks::<4>()
    .0
    .iter()
    .map(|chunk| f32::from_le_bytes(*chunk))
    .collect()
}

/// Little-endian 16-bit floats, widened by `widen`.
fn as_f32_from(data: &[u8], widen: fn(u16) -> f32) -> Vec<f32> {
  data
    .as_chunks::<2>()
    .0
    .iter()
    .map(|chunk| widen(u16::from_le_bytes(*chunk)))
    .collect()
}

/// A bfloat16 as the `f32` with the same top sixteen bits.
fn bfloat(bits: u16) -> f32 {
  f32::from_bits(u32::from(bits) << 16)
}

/// An IEEE half precision float as an `f32`, exactly.
fn half(bits: u16) -> f32 {
  let sign = u32::from(bits >> 15) << 31;
  let exponent = u32::from((bits >> 10) & 0x1f);
  let fraction = u32::from(bits & 0x3ff);

  match exponent {
    // Zero and subnormals: `fraction * 2^-24`, exact in `f32`.
    0 => {
      let magnitude = f32::from(bits & 0x3ff) * 2.0_f32.powi(-24);

      if sign == 0 { magnitude } else { -magnitude }
    }
    // Infinities and NaNs keep their fraction.
    0x1f => f32::from_bits(sign | 0x7f80_0000 | (fraction << 13)),
    // Normal numbers: rebias 15 to 127.
    _ => f32::from_bits(sign | ((exponent + 112) << 23) | (fraction << 13)),
  }
}

/// The tensors of the bytes of a weight file, with where each lies.
///
/// # Errors
///
/// `WeightsError` for a file that is none of the containers, is malformed, or is a PyTorch archive.
fn index(bytes: &[u8]) -> PyResult<(&'static str, Vec<Entry>)> {
  let kind = inspect_bytes(bytes).map_err(to_py_weights)?.format;
  let base = bytes.as_ptr() as usize;

  let place = |view: TensorView<'_>| Entry {
    name: view.name.to_owned(),
    dtype: view.dtype,
    shape: view.shape.to_vec(),
    start: (view.bytes.as_ptr() as usize).saturating_sub(base),
    end: (view.bytes.as_ptr() as usize).saturating_sub(base) + view.bytes.len(),
  };

  let tensors = match kind {
    FormatKind::Bpk => bpk::header(bytes)
      .and_then(|header| header.views(bytes).map(|views| views.into_iter().map(place).collect()))
      .map_err(to_py_weights)?,
    FormatKind::Safetensors => safetensors::header(bytes)
      .and_then(|header| header.views(bytes).map(|views| views.into_iter().map(place).collect()))
      .map_err(to_py_weights)?,
    FormatKind::Onnx => onnx::initializers(bytes)
      .map(|found| found.iter().map(|initializer| place(initializer.view())).collect())
      .map_err(to_py_weights)?,
    FormatKind::Torch => {
      return Err(refuse(
        "a PyTorch archive keeps its tensor names in a pickle, which is not read; `inspect` lists its entries",
      ));
    }
  };

  Ok((Format::of(kind).name(), tensors))
}

/// Reads the file at `path`, checks it is the container `wanted` names, and indexes its tensors.
///
/// # Errors
///
/// `WeightsError` for a file that cannot be read, is not the container asked for, or does not index.
pub(super) fn read(py: Python<'_>, path: PathBuf, wanted: Option<&'static str>) -> PyResult<PyWeights> {
  let held = py.detach(move || -> PyResult<Held> {
    let bytes = fs::read(&path).map_err(|error| refuse(format!("{}: {error}", path.display())))?;
    let (format, tensors) = index(&bytes)?;

    if let Some(wanted) = wanted.filter(|&wanted| wanted != format) {
      return Err(refuse(format!("{} is a {format} file, not {wanted}", path.display())));
    }

    let by_name = tensors
      .iter()
      .enumerate()
      .map(|(at, tensor)| (tensor.name.clone(), at))
      .collect();

    Ok(Held {
      path,
      format,
      bytes,
      tensors,
      by_name,
      digest: OnceLock::new(),
    })
  })?;

  Ok(PyWeights { inner: Arc::new(held) })
}
