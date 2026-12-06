//! `Weights`: a weight file read whole, its tensors handed out by name as read-only arrays.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use the::formats::{Dtype, FormatKind, TensorView, bpk, digest, inspect_bytes, onnx, safetensors};
use the::nn::weights::Format;

use super::decode::{self, Values, shape_of};
use super::{refuse, to_py_weights};
use crate::choice::Choice;
use crate::convert::quoted;

/// Where one tensor lies in the file.
pub(super) struct Entry {
  /// Its path, such as `encoder.layers.0.norm.weight`.
  pub(super) name: String,
  /// Its element type.
  pub(super) dtype: Dtype,
  /// Its dimensions, outermost first.
  pub(super) shape: Vec<u64>,
  /// The first byte of its data.
  pub(super) start: usize,
  /// One past its last byte.
  end: usize,
}

/// A weight file's bytes and the index of its tensors.
pub(super) struct Held {
  /// The file.
  path: PathBuf,
  /// Its container's name.
  format: Format,
  /// The file's bytes.
  pub(super) bytes: Vec<u8>,
  /// The tensors, in file order.
  pub(super) tensors: Vec<Entry>,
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
    self.place(name).map(|(_, entry)| entry)
  }

  /// The tensor called `name`, with its place in file order.
  ///
  /// # Errors
  ///
  /// `KeyError` naming the tensor.
  pub(super) fn place(&self, name: &str) -> PyResult<(usize, &Entry)> {
    self
      .by_name
      .get(name)
      .and_then(|&at| self.tensors.get(at).map(|entry| (at, entry)))
      .ok_or_else(|| {
        PyKeyError::new_err(format!(
          "the file has no tensor {}; `names()` lists the {} it holds",
          quoted(name),
          self.tensors.len()
        ))
      })
  }

  /// The tensor's bytes, as written in the file.
  pub(super) fn data(&self, entry: &Entry) -> &[u8] {
    self.bytes.get(entry.start..entry.end).unwrap_or_default()
  }

  /// The bytes of the tensor at `at` in file order; empty for a place the file has no tensor at.
  pub(super) fn data_at(&self, at: usize) -> &[u8] {
    self.tensors.get(at).map_or(&[][..], |entry| self.data(entry))
  }
}

/// A weight file's tensors, readable by name.
///
/// `tensor` copies one tensor out of the file into an array of its own, read-only: `float32`, `float64`, `int64` or
/// `uint8`, the narrower and wider types widened to the nearest of these (`float16` and `bfloat16` to `float32`,
/// `int8`, `int16` and `int32` to `int64`, a boolean to `uint8`). `tensors` gives every tensor in one call, those
/// already stored as their values without a copy.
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
  fn format(&self) -> Choice<Format> {
    Choice(self.inner.format)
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
    let shape = shape_of(entry);

    let (held, bytes) = (Arc::clone(&self.inner), entry.start..entry.end);
    let values = py.detach(move || Values::of(dtype, held.bytes.get(bytes).unwrap_or_default()));

    values.into_array(py, &shape)
  }

  /// Every tensor, or those named, by name: each as `tensor` gives it, in one call.
  ///
  /// A tensor whose stored bytes already are its values (`float32`, `float64`, `int64`, `uint8` and booleans, the
  /// last as `uint8`, on a little-endian machine, aligned in the file) is a read-only view of the file's bytes,
  /// without a copy, that keeps them alive; every other tensor is decoded into an array of its own. The decoding runs
  /// on the thread pool with the interpreter released.
  ///
  /// Args:
  ///     names: The tensors to read; every tensor, in file order, when None.
  ///
  /// Returns:
  ///     Each tensor's name mapped to its values, read-only, in the tensor's shape; a scalar is one element.
  ///
  /// Raises:
  ///     KeyError: A name is not a tensor of the file; nothing is decoded then.
  #[pyo3(signature = (
    names: "typing.Sequence[str] | None" = None,
  ) -> "dict[str, numpy.typing.NDArray[numpy.float32 | numpy.float64 | numpy.int64 | numpy.uint8]]")]
  fn tensors<'py>(&self, py: Python<'py>, names: Option<Vec<String>>) -> PyResult<Bound<'py, PyDict>> {
    decode::tensors(py, &self.inner, names)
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
      self.inner.format.name(),
      self.inner.tensors.len()
    )
  }
}

/// The tensors of the bytes of a weight file, with where each lies.
///
/// # Errors
///
/// `WeightsError` for a file that is none of the containers, is malformed, or is a PyTorch archive.
fn index(bytes: &[u8]) -> PyResult<(Format, Vec<Entry>)> {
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

  Ok((Format::of(kind), tensors))
}

/// Reads the file at `path`, checks it is the container `wanted` names, and indexes its tensors.
///
/// # Errors
///
/// `WeightsError` for a file that cannot be read, is not the container asked for, or does not index.
pub(super) fn read(py: Python<'_>, path: PathBuf, wanted: Option<Format>) -> PyResult<PyWeights> {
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
