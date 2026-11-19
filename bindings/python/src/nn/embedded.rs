//! `Embedded`: a finished run's held-out embeddings with their readings, as read-only arrays.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use the::compute::{Compute, DeviceSpec};
use the::store::{Cancel, Key, Store};
use the::view::{NO_ROLE, Role};

use super::NnError;
use crate::cancel::run_cancellable;
use crate::compute::{process_settings, to_py_compute};
use crate::train::to_py_train_as;
use crate::verdict::PyReadings;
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

/// A message as an `NnError`.
fn refuse(message: String) -> PyErr {
  PyErr::new::<NnError, _>(message)
}

/// One finished run's held-out embeddings of one role: a vector per reading, with the reading itself.
///
/// The arrays are read-only. `roles` holds each row's code, the index into `thought_embeddings.view.ROLES`. Row `i`
/// of `vectors` is reading `i` of `readings`, so the two make a `verdict.Embeddings` as they are.
///
/// Example:
///     >>> embedded = nn.embed(store, run, role='test')
///     >>> embedded.vectors.shape == (len(embedded), embedded.dim)
///     True
///     >>> scored = verdict.Embeddings(embedded.vectors, embedded.readings)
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

/// The embeddings of `run`'s readings of `role`: found in the store, or computed on `device` and stored.
///
/// # Errors
///
/// `ComputeError` for a device name that does not parse or names no device here, `ValueError` for a role `embed`
/// does not take, `NnError` when the run is unknown or has not finished, `StoreError` when the store fails, and
/// `KeyboardInterrupt`.
pub(super) fn embed(py: Python<'_>, store: &Store, run: &str, role: &str, device: &str) -> PyResult<PyEmbedded> {
  device.parse::<DeviceSpec>().map_err(to_py_compute)?;

  let wanted = roles_of(role)?;
  let settings = process_settings(Some(store)).map_err(to_py_compute)?;
  let (store, run, role, device) = (store.clone(), run.to_owned(), role.to_owned(), device.to_owned());
  let cancel = Cancel::new();
  let watch = cancel.clone();

  let (held, readings) = run_cancellable(
    py,
    "embed",
    &cancel,
    std::convert::identity,
    move || -> PyResult<(Held, PyReadings)> {
      let key = the::runs::list::resolve(&store, &run).map_err(|error| refuse(error.to_string()))?;
      let finished = the::train::find_finished(&store, &key)
        .map_err(|error| to_py_train_as(error, refuse))?
        .ok_or_else(|| {
          refuse(format!(
            "the run {} has not finished, so it has no embeddings: train it to its end first",
            key.to_hex()
          ))
        })?;
      let compute = Compute::resolve(Some(&device), &settings).map_err(to_py_compute)?;

      let embedded = the::train::embed_with_readings(&store, &finished, &wanted, &compute, &watch)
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
    },
  )?;

  Ok(PyEmbedded {
    inner: Arc::new(held),
    readings,
  })
}
