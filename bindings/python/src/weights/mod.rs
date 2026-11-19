//! `thought_embeddings.weights`: the weight containers as data, what a weight file holds, a run's weights written
//! to one, and a file's tensors read back as arrays.
//!
//! Containers are read by `the-formats` without a tensor library, so inspecting and loading need no device; an export
//! rebuilds the run's model on the CPU and writes it through the training crate's one export.

mod loaded;

use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::{Value, json};
use the::compute::Compute;
use the::nn::weights::{Format, Naming, describe};
use the::store::Cancel;
use the::train::export::{ExportOptions, check};

pub(crate) use loaded::PyWeights;

use crate::cancel::run_cancellable;
use crate::compute::{process_settings, to_py_compute};
use crate::error::native_error;
use crate::store::PyStore;
use crate::train::to_py_train_as;

native_error! {
  /// An error raised by a weight container: a file that is none of them, a bad header, or a refused conversion.
  ///
  /// A tensor of a type no container here holds, an export a container cannot hold, or a run that cannot be exported
  /// (unknown, not finished, or without the state asked for) raises it too.
  ///
  /// Store failures raise `StoreError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     weights.inspect('not-a-weight-file.bin')
  ///     ... except thought_embeddings.weights.WeightsError as error:
  ///     ...     print(type(error).__name__)
  ///     WeightsError
  WeightsError in "thought_embeddings.weights";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(WeightsError('unknown format'))
  ///     'unknown format'
  new;

  /// The container reader's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps a container error to its Python exception.
pub(crate) fn to_py_weights(error: impl std::fmt::Display) -> PyErr {
  PyErr::new::<WeightsError, _>(error.to_string())
}

/// A message as a `WeightsError`.
pub(crate) fn refuse(message: impl Into<String>) -> PyErr {
  PyErr::new::<WeightsError, _>(message.into())
}

/// The containers, with what each can do and what it cannot carry.
///
/// Returns:
///     One record per container: `name`, `extension`, `read` and `write` (whether a module's weights are read from
///     it and written to it), `namings` (the tensor names it can carry), `limits` and `inspect` (every container can
///     be inspected).
///
/// Example:
///     >>> [(row['name'], row['read'], row['write']) for row in _native.weights.formats()][-1]
///     ('onnx', False, True)
#[pyfunction]
#[pyo3(signature = () -> "list[dict[str, object]]")]
pub(crate) fn formats(py: Python<'_>) -> PyResult<Py<PyAny>> {
  let rows: Vec<Value> = Format::ALL
    .iter()
    .map(|&format| {
      json!({
        "name": format.name(),
        "extension": format.extension(),
        "read": format != Format::Onnx,
        "write": true,
        "namings": format.namings().iter().map(|naming| naming.name()).collect::<Vec<_>>(),
        "limits": format.limits(),
        "inspect": true,
      })
    })
    .collect();

  Ok(crate::convert::to_python(py, &Value::Array(rows))?.unbind())
}

/// Reads what a weight file holds: its container, tensors, metadata, and graph or archive entries.
///
/// The header alone is read, never the tensors, so a file of any size inspects at once. A PyTorch archive lists its
/// zip entries; the tensor names live in its pickle, which is not read.
///
/// Args:
///     path: The weight file.
///
/// Returns:
///     A record: `format`, `tensors` (name, dtype, shape, offset, length and Burn parameter id), `metadata`, `graph`
///     (ONNX only, else None) and `entries` (PyTorch only).
///
/// Raises:
///     WeightsError: The file is unreadable, is none of the four containers, or is malformed.
///
/// Example:
///     >>> _native.weights.inspect('model.safetensors')['format']
///     'safetensors'
#[pyfunction]
#[pyo3(signature = (path) -> "dict[str, object]")]
pub(crate) fn inspect(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
  let contents = py.detach(move || the::formats::inspect(&path)).map_err(to_py_weights)?;

  Ok(crate::convert::to_python(py, &describe(&contents))?.unbind())
}

/// Writes a finished run's weights to a file, in any of the four containers, with Burn's or PyTorch's names.
///
/// The model is rebuilt from the run's recipe on the CPU and its selected weights are written; with `state`, the
/// weights of the run's last state are written instead, with the optimiser's state that belongs to them. A `bpk` is
/// written anew with the run's key and which weights it holds in its metadata: the same weights, with the same digest,
/// as the run's own burnpack. Its card is written beside the file. Everything goes to a folder beside the file
/// first and is renamed into place, so a file already there is replaced whole or not at all. What a container cannot
/// hold is refused before anything is read. The interpreter is free meanwhile, and Ctrl-C stops the work.
///
/// Args:
///     store: The store the run lives in.
///     run: The run, by key, name or a unique prefix of its key.
///     path: The file to write.
///     format: The container to write.
///     naming: The tensor names to write: Burn's, or PyTorch's.
///     state: Whether the optimiser's state rides along.
///
/// Returns:
///     The path written.
///
/// Raises:
///     WeightsError: The container cannot hold what is asked (PyTorch names in a `bpk` or an ONNX graph, Burn names
///         in a `torch` file, the optimiser state in `torch` or `onnx`), the run is unknown or has not finished, it
///         kept no last state when `state` is asked, or the file cannot be written.
///     ValueError: The format or the naming is not one this call knows.
///     ComputeError: The CPU device cannot be opened.
///     StoreError: The store failed.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.weights.export(store, run, 'model.pt', format='torch', naming='torch')
///     PosixPath('model.pt')
#[pyfunction]
#[pyo3(signature = (
  store,
  run,
  path,
  *,
  format: "typing.Literal['bpk', 'safetensors', 'torch', 'onnx']" = "safetensors",
  naming: "typing.Literal['burn', 'torch']" = "burn",
  state = false,
))]
pub(crate) fn export(
  py: Python<'_>,
  store: &PyStore,
  run: &str,
  path: PathBuf,
  format: &str,
  naming: &str,
  state: bool,
) -> PyResult<PathBuf> {
  let format = Format::ALL
    .into_iter()
    .find(|candidate| candidate.name() == format)
    .ok_or_else(|| {
      PyValueError::new_err(format!(
        "unknown format {format:?}; choose one of bpk, safetensors, torch, onnx"
      ))
    })?;
  let naming = Naming::from_name(naming)
    .ok_or_else(|| PyValueError::new_err(format!("unknown naming {naming:?}; choose one of burn, torch")))?;
  let options = ExportOptions {
    format,
    naming,
    state,
    ..ExportOptions::default()
  };

  check(&options).map_err(to_py_weights)?;

  let store = store.inner.clone();
  let settings = process_settings(Some(&store)).map_err(to_py_compute)?;
  let run = run.to_owned();
  let cancel = Cancel::new();
  let watch = cancel.clone();

  run_cancellable(
    py,
    "export",
    &cancel,
    std::convert::identity,
    move || -> PyResult<PathBuf> {
      let key = the::runs::list::resolve(&store, &run).map_err(to_py_weights)?;
      let finished = the::train::find_finished(&store, &key)
        .map_err(|error| to_py_train_as(error, refuse))?
        .ok_or_else(|| {
          refuse(format!(
            "the run {} has not finished, so it has no weights to export",
            key.to_hex()
          ))
        })?;
      // The weights are host data: the CPU rebuilds the model as well as any device, and is always there.
      let compute = Compute::resolve(Some("flex"), &settings).map_err(to_py_compute)?;

      let report = the::train::export(&store, &finished, &path, &options, &compute, &watch)
        .map_err(|error| to_py_train_as(error, refuse))?;

      Ok(report.path)
    },
  )
}

/// Reads a weight file whole and makes its tensors readable by name.
///
/// The file is read into memory once; every `tensor` is copied out of it into an array of its own.
///
/// Args:
///     path: The weight file: burnpack, safetensors, or an ONNX graph (its initializers).
///     format: The container the file must be; whatever it is when None.
///
/// Returns:
///     The weights: `names`, `digest` and `tensor`.
///
/// Raises:
///     WeightsError: The file is unreadable or malformed, is not the container asked for, or is a PyTorch archive,
///         whose tensor names live in a pickle that is not read.
///
/// Example:
///     >>> _native.weights.load('model.safetensors').names[0]
///     'linear.weight'
#[pyfunction]
#[pyo3(signature = (
  path,
  *,
  format: "typing.Literal['bpk', 'safetensors', 'torch', 'onnx'] | None" = None,
) -> "Weights")]
pub(crate) fn load(py: Python<'_>, path: PathBuf, format: Option<&str>) -> PyResult<PyWeights> {
  let wanted = format
    .map(|name| {
      Format::ALL
        .into_iter()
        .find(|candidate| candidate.name() == name)
        .map(Format::name)
        .ok_or_else(|| {
          PyValueError::new_err(format!(
            "unknown format {name:?}; choose one of bpk, safetensors, torch, onnx"
          ))
        })
    })
    .transpose()?;

  loaded::read(py, path, wanted)
}
