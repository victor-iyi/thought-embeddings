//! `Embedded`: a finished run's held-out embeddings with their readings, as read-only arrays.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use the::compute::{DeviceSpec, Settings};
use the::store::{Cancel, Key, Store};
use the::verdict::Embeddings;
use the::view::{NO_ROLE, Role};

use super::refuse;
use crate::cancel::run_cancellable;
use crate::compute::{process_settings, to_py_compute};
use crate::task::{PyTask, start_thread};
use crate::train::{Beside, to_py_train_as};
use crate::verdict::{PyEmbeddings, PyReadings};
use crate::view::{NdArray, array};

/// What `embed` returns for one role of a run's fold, besides its readings.
struct Held {
  /// The embeddings artifact's key.
  key: Key,
  /// The run's key.
  run: Key,
  /// The role asked for.
  role: String,
  /// Values per row.
  dim: usize,
  /// Each row's unit.
  units: Vec<u32>,
  /// Each row's role code, or [`NO_ROLE`].
  roles: Vec<u8>,
  /// The rows, row-major.
  vectors: Vec<f32>,
}

/// One finished run's held-out embeddings of one role: a vector per reading, with the reading itself.
///
/// The arrays are read-only. `roles` holds each row's code, the index into `thought_embeddings.view.ROLES`. Row `i`
/// of `vectors` is reading `i` of `readings`: `embeddings()` makes the `verdict.Embeddings` of the two, and
/// `verdict.Embeddings(vectors, readings)` the same.
///
/// Example:
///     >>> embedded = nn.embed(store, run, role='test')
///     >>> embedded.vectors.shape == (len(embedded), embedded.dim)
///     True
///     >>> scored = embedded.embeddings()
#[pyclass(name = "Embedded", module = "thought_embeddings.nn", frozen)]
pub(crate) struct PyEmbedded {
  /// The rows and what they belong to.
  inner: Arc<Held>,
  /// One reading per row, in the same order: built once, shared by every access.
  readings: PyReadings,
}

#[pymethods]
impl PyEmbedded {
  /// The embeddings artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key.to_hex()
  }

  /// The run's key, as 64 hex characters.
  #[getter]
  fn run(&self) -> String {
    self.inner.run.to_hex()
  }

  /// The role the rows belong to: `train`, `validation`, `test`, or `all`.
  #[getter]
  fn role(&self) -> &str {
    &self.inner.role
  }

  /// The vectors' width.
  #[getter]
  fn dim(&self) -> usize {
    self.inner.dim
  }

  /// Each row's unit, as a row of the fold's unit table.
  ///
  /// Returns:
  ///     The units, read-only.
  #[getter]
  fn units<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.inner, |held| Ok(held.units.as_slice()), &[])
  }

  /// Each row's role code: the index into `ROLES`, or 255 for a reading with no role in the fold.
  ///
  /// Returns:
  ///     The codes, read-only.
  #[getter]
  fn roles<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u8>> {
    array(py, &self.inner, |held| Ok(held.roles.as_slice()), &[])
  }

  /// One vector per reading, in unit order.
  ///
  /// Returns:
  ///     The vectors, `(len(units), dim)`, read-only.
  #[getter]
  fn vectors<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, f32>> {
    array(py, &self.inner, |held| Ok(held.vectors.as_slice()), &[self.inner.dim])
  }

  /// Who read what, one reading per row: subject, task, stimulus and word count, as `verdict.Readings`.
  ///
  /// Returns:
  ///     The readings, in the rows' order, with each row's unit and fold role (`rows`, `roles`, `with_role`).
  #[getter]
  fn readings(&self) -> PyReadings {
    self.readings.clone()
  }

  /// The rows and their readings as `verdict.Embeddings`, as the two-argument constructor makes them.
  ///
  /// The vectors are widened to the scorer's `float64` once, on the thread pool with the interpreter released,
  /// and the readings are shared, not copied.
  ///
  /// Args:
  ///     name: What the scorecards' basis calls the dataset.
  ///
  /// Returns:
  ///     The embeddings, ready to score.
  ///
  /// Raises:
  ///     ValueError: The vectors have no column.
  #[pyo3(signature = (*, name = "embeddings"))]
  fn embeddings(&self, py: Python<'_>, name: &str) -> PyResult<PyEmbeddings> {
    if self.inner.dim == 0 {
      return Err(PyValueError::new_err("vectors needs at least one column"));
    }

    let narrow = &self.inner.vectors;
    let values: Vec<f64> = py.detach(|| narrow.par_iter().map(|&value| f64::from(value)).collect());
    let vectors = Embeddings::new(values, self.inner.dim).map_err(|error| PyValueError::new_err(error.to_string()))?;

    Ok(PyEmbeddings::from_parts(name.to_owned(), &self.readings, vectors))
  }

  /// The number of readings.
  fn __len__(&self) -> usize {
    self.inner.units.len()
  }

  /// The embeddings as Python would spell a constructor call: the run's key, the role and the shape.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "Embedded(run={:?}, role={:?}, readings={}, dim={})",
      &self.inner.run.to_hex()[..8],
      self.inner.role,
      self.inner.units.len(),
      self.inner.dim
    )
  }
}

/// The fold roles `role` names: one of them, or every role for `all`.
///
/// # Errors
///
/// `ValueError` for a role `embed` does not take.
fn roles_of(role: &str) -> PyResult<Vec<Role>> {
  match role {
    "train" => Ok(vec![Role::Train]),
    "validation" => Ok(vec![Role::Validation]),
    "test" => Ok(vec![Role::Test]),
    "all" => Ok(Role::ALL.to_vec()),
    _ => Err(PyValueError::new_err(format!(
      "unknown role {role:?}; choose one of train, validation, test, all"
    ))),
  }
}

/// What a finished body of `embed` hands back: the rows and their readings.
type Rows = (Held, PyReadings);

/// The body of `embed` and `start_embed`: the run found while the device opens, its rows found or computed.
fn embedding(
  store: Store,
  run: String,
  role: String,
  wanted: Vec<Role>,
  device: String,
  settings: Settings,
) -> impl FnOnce(&Cancel) -> PyResult<Rows> + Send + 'static {
  move |cancel: &Cancel| {
    let (compute, (key, finished)) = the::train::host::resolve_beside(Some(&device), &settings, || {
      let key = the::runs::list::resolve(&store, &run).map_err(|error| Beside(refuse(error.to_string())))?;
      let finished = the::train::find_finished(&store, &key)
        .map_err(|error| Beside(to_py_train_as(error, refuse)))?
        .ok_or_else(|| {
          Beside(refuse(format!(
            "the run {} has not finished, so it has no embeddings: train it to its end first",
            key.to_hex()
          )))
        })?;

      Ok::<_, Beside>((key, finished))
    })
    .map_err(PyErr::from)?;

    let embedded = the::train::embed_with_readings(&store, &finished, &wanted, &compute, cancel)
      .map_err(|error| to_py_train_as(error, refuse))?;
    let rows = embedded.embeddings;

    let held = Held {
      key: rows.key,
      run: key,
      role,
      dim: rows.dim,
      units: rows.units,
      roles: rows
        .roles
        .iter()
        .map(|held| held.map_or(NO_ROLE, |role| role as u8))
        .collect(),
      vectors: rows.vectors,
    };

    Ok((held, PyReadings::from_units(embedded.readings)))
  }
}

/// The body of `embed` for `run`, `role` and `device`, its arguments checked first.
///
/// # Errors
///
/// `ComputeError` for a device name that does not parse or a store whose compute area fails, and `ValueError` for a
/// role `embed` does not take.
fn embed_body(
  store: &Store,
  run: &str,
  role: &str,
  device: &str,
) -> PyResult<impl FnOnce(&Cancel) -> PyResult<Rows> + Send + 'static> {
  device.parse::<DeviceSpec>().map_err(to_py_compute)?;

  let wanted = roles_of(role)?;
  let settings = process_settings(Some(store)).map_err(to_py_compute)?;

  Ok(embedding(
    store.clone(),
    run.to_owned(),
    role.to_owned(),
    wanted,
    device.to_owned(),
    settings,
  ))
}

/// The embeddings of `run`'s readings of `role`: found in the store, or computed on `device` and stored.
///
/// # Errors
///
/// `ComputeError` for a device name that does not parse or names no device here, `ValueError` for a role `embed`
/// does not take, `NnError` when the run is unknown or has not finished, `StoreError` when the store fails or `cancel`
/// fires, and `KeyboardInterrupt`.
pub(super) fn embed(
  py: Python<'_>,
  store: &Store,
  run: &str,
  role: &str,
  device: &str,
  cancel: &Cancel,
) -> PyResult<PyEmbedded> {
  let (body, watch) = (embed_body(store, run, role, device)?, cancel.clone());

  let (held, readings) = run_cancellable(py, "embed", cancel, std::convert::identity, move || body(&watch))?;

  Ok(PyEmbedded {
    inner: Arc::new(held),
    readings,
  })
}

/// [`embed`] as a Task: its body on a Task thread, the `Embedded` made on the loop's thread.
///
/// # Errors
///
/// The argument errors of [`embed`], and `RuntimeError` outside a running loop.
pub(super) fn start_embed(
  py: Python<'_>,
  store: &Store,
  run: &str,
  role: &str,
  device: &str,
  cancel: Cancel,
) -> PyResult<PyTask> {
  let body = embed_body(store, run, role, device)?;

  start_thread(py, "embed", cancel, move |cancel| {
    let (held, readings) = body(cancel)?;

    Ok(Box::new(move |py| {
      let embedded = PyEmbedded {
        inner: Arc::new(held),
        readings,
      };

      Ok(Py::new(py, embedded)?.into_any())
    }))
  })
}
