//! `thought_embeddings.train`: the parts a recipe is made of, recipes, the catalogue, plans, single runs and the run
//! matrix.
//!
//! Every call is a thin layer over [`the::train`]. The catalogue and the text model's registry are those of the
//! workspace that encloses the working directory, as on the command line; no call takes a workspace. Training runs
//! with the interpreter released, on a thread of the extension, and Ctrl-C becomes a stop (see [`launch`]).

mod launch;
mod plans;
mod recipe;
mod specs;

use pyo3::prelude::*;
use the::train::error::TrainError as Error;
use the::train::parts::{PARTS, PartInfo, Slot};

pub(crate) use launch::{ORIGIN, launch, matrix, run, settings_of};
pub(crate) use plans::{PyPlan, PyPlannedRun, plan, short, start_plan};
pub(crate) use recipe::PyRecipe;
pub(crate) use specs::{PyCatalog, PyRunSpec, Spec, catalog, scratch};

use crate::compute::to_py_compute;
use crate::convert::plain;
use crate::error::native_error;
use crate::store::to_py;
use crate::verdict::to_py_verdict;
use crate::view::to_py_view;

native_error! {
  /// An error raised by training.
  ///
  /// Raised for a recipe that does not read, a catalogue entry or name that does not exist, a held-out subject with
  /// no fold, a run another process holds or another writer superseded, and a run that fails.
  ///
  /// Store failures raise `StoreError`, device failures `ComputeError`, and the view's and Verdict's failures their
  /// own classes instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     train.Recipe.parse('schema = 9')
  ///     ... except thought_embeddings.train.TrainError as error:
  ///     ...     print('schema' in str(error))
  ///     True
  TrainError in "thought_embeddings.train";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(TrainError('no fold'))
  ///     'no fold'
  new;

  /// Training's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// A Python exception met by the reads that run while a device opens beside them; a device's error converts into it.
pub(crate) struct Beside(pub(crate) PyErr);

impl From<the::compute::ComputeError> for Beside {
  fn from(error: the::compute::ComputeError) -> Self {
    Self(to_py_compute(error))
  }
}

impl From<Beside> for PyErr {
  fn from(beside: Beside) -> Self {
    beside.0
  }
}

/// A message as a `TrainError`.
pub(crate) fn refuse(message: impl Into<String>) -> PyErr {
  PyErr::new::<TrainError, _>(message.into())
}

/// Maps a training error to its Python exception: the store, device, view, Verdict and runs layers keep their own
/// classes, a cancellation is the store's, and everything else is a `TrainError`.
pub(crate) fn to_py_train_error(error: Error) -> PyErr {
  to_py_train_as(error, refuse)
}

/// Maps a training error met by another module's call: the store, device, view, Verdict and runs layers keep their own
/// classes, a cancellation is the store's, and everything else becomes the class `other` makes from the message.
pub(crate) fn to_py_train_as(error: Error, other: fn(String) -> PyErr) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    Error::Cancelled => to_py(the::store::StoreError::Cancelled),
    Error::Compute(error) => to_py_compute(error),
    Error::View(error) => to_py_view(error),
    Error::Verdict(error) => to_py_verdict(error),
    Error::Runs(error) => crate::runs::to_py_runs(error),
    other_error => other(other_error.to_string()),
  }
}

/// The parts a recipe can name, slot by slot, each with its fields and defaults.
///
/// Args:
///     slot: Only this slot's parts, by its name in `SLOTS`; every slot's when None.
///
/// Returns:
///     One record per part, in slot order and kind order within a slot: `slot`, `kind`, `version`, `summary`,
///     `fields` (each `name`, `kind`, `default` as TOML text, `doc`) and `requires`.
///
/// Raises:
///     ValueError: The slot is not one of the slots (the message lists them).
///
/// Example:
///     >>> [part['kind'] for part in _native.train.parts('loss')]
///     ['info_nce']
#[pyfunction]
#[pyo3(signature = (slot = None) -> "list[dict[str, object]]")]
pub(crate) fn parts(py: Python<'_>, slot: Option<&str>) -> PyResult<Py<PyAny>> {
  let slot = slot
    .map(|slot| {
      Slot::from_name(slot).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
          "unknown slot {slot:?}; choose one of {}",
          Slot::NAMES.join(", ")
        ))
      })
    })
    .transpose()?;

  let chosen: Vec<&PartInfo> = PARTS
    .iter()
    .filter(|part| slot.is_none_or(|slot| part.slot == slot))
    .collect();

  Ok(plain(py, &chosen)?.unbind())
}
