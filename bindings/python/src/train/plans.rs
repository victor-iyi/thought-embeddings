//! Plans: an experiment's runs on a dataset, each with its key, and the call that makes one.

use std::sync::Arc;

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use the::hub::Registry;
use the::store::{Cancel, Store};
use the::text::Provider;
use the::train::catalog::ProtocolName;
use the::train::{Plan, PlanOptions, PlannedRun};

use super::launch::settings_of;
use super::specs::{PyRunSpec, Spec, found};
use super::{Beside, to_py_train_error};
use crate::cancel::{PyCancel, job_cancel};
use crate::choice::Choice;
use crate::convert;
use crate::models::to_py_model;
use crate::store::PyStore;
use crate::task::{Deliver, PyTask, run_body, start_thread};

/// One run of a plan: its name, key, bill of inputs and spec.
///
/// Example:
///     >>> planned = plan[0]
///     >>> planned.arm, planned.seed
///     ('base', 1)
#[pyclass(name = "PlannedRun", module = "thought_embeddings.train", frozen)]
#[derive(Clone)]
pub(crate) struct PyPlannedRun {
  /// The library's planned run.
  pub(crate) inner: Arc<PlannedRun>,
}

#[pymethods]
impl PyPlannedRun {
  /// The run's name: `experiment/arm/dataset/protocol/held-out/seed`.
  #[getter]
  fn name(&self) -> String {
    self.inner.name.clone()
  }

  /// The run's key, as 64 hex characters: the same the command line prints.
  #[getter]
  fn key(&self) -> String {
    self.inner.key.to_hex()
  }

  /// The key of the bill of inputs the run reads.
  #[getter]
  fn bill(&self) -> String {
    self.inner.bill.to_hex()
  }

  /// The arm.
  #[getter]
  fn arm(&self) -> String {
    self.inner.spec.arm.clone()
  }

  /// The held-out subject.
  #[getter]
  fn held_out(&self) -> String {
    self.inner.spec.held_out.clone()
  }

  /// The seed.
  #[getter]
  fn seed(&self) -> u64 {
    self.inner.spec.seed
  }

  /// The run's spec, as `run` takes it.
  #[getter]
  fn spec(&self) -> PyRunSpec {
    PyRunSpec {
      inner: Arc::new(Spec::Ready(self.inner.spec.clone())),
    }
  }

  /// The planned run as Python would spell a summary of it, its key shortened to 8 hex digits.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> plan[0]
  ///     PlannedRun(name='demo/base/demo/loso/S1/1', key='...')
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "PlannedRun(name={}, key={})",
      convert::repr(py, &self.inner.name)?,
      convert::repr(py, short(&self.inner.key.to_hex()))?
    ))
  }
}

/// The first 8 hex digits of a key.
pub(crate) fn short(hex: &str) -> &str {
  hex.get(..8).unwrap_or(hex)
}

/// An experiment's runs on a dataset: every arm, fold and seed asked for, each with its key.
///
/// A plan is a store artifact: planning it again is a hit, and its key is the one `the train plan` prints. In a
/// notebook it draws each run's state and, once evaluated, its held-out score bar.
///
/// Example:
///     >>> plan = train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])
///     >>> len(plan), plan.experiment
///     (6, 'demo')
#[pyclass(name = "Plan", module = "thought_embeddings.train", frozen)]
pub(crate) struct PyPlan {
  /// The library's plan.
  pub(crate) inner: Arc<Plan>,
  /// The store it was planned in, which its runs' states are read from.
  pub(crate) store: Store,
}

#[pymethods]
impl PyPlan {
  /// The `train.plan` artifact's key.
  #[getter]
  fn key(&self) -> String {
    self.inner.key.to_hex()
  }

  /// The experiment.
  #[getter]
  fn experiment(&self) -> String {
    self.inner.experiment.clone()
  }

  /// The dataset.
  #[getter]
  fn dataset(&self) -> String {
    self.inner.dataset.clone()
  }

  /// The protocol.
  #[getter]
  fn protocol(&self) -> Choice<ProtocolName> {
    Choice(self.inner.protocol)
  }

  /// The key of the dataset index the plan names.
  #[getter]
  fn index(&self) -> String {
    self.inner.index.to_hex()
  }

  /// The runs, in plan order.
  #[getter]
  fn runs(&self) -> Vec<PyPlannedRun> {
    self
      .inner
      .runs
      .iter()
      .map(|run| PyPlannedRun {
        inner: Arc::new(run.clone()),
      })
      .collect()
  }

  /// How many runs the plan holds.
  ///
  /// Returns:
  ///     The count.
  fn __len__(&self) -> usize {
    self.inner.runs.len()
  }

  /// One run by its place in the plan; negative counts from the end.
  ///
  /// Args:
  ///     index: The place.
  ///
  /// Returns:
  ///     The planned run.
  ///
  /// Raises:
  ///     IndexError: There is no run at that place.
  fn __getitem__(&self, index: isize) -> PyResult<PyPlannedRun> {
    let count = self.inner.runs.len();
    let at = if index < 0 { index + count.cast_signed() } else { index };

    usize::try_from(at)
      .ok()
      .and_then(|at| self.inner.runs.get(at))
      .map(|run| PyPlannedRun {
        inner: Arc::new(run.clone()),
      })
      .ok_or_else(|| PyIndexError::new_err(crate::error::out_of_range("run", index, count)))
  }

  /// The runs, in plan order.
  ///
  /// Returns:
  ///     An iterator over the planned runs.
  fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
    pyo3::types::PyList::new(py, self.runs())?.try_iter()
  }

  /// The plan as Python would spell a summary of it, its key shortened to 8 hex digits.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> plan
  ///     Plan(experiment='demo', dataset='demo', protocol='loso', runs=4, key='...')
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Plan(experiment={}, dataset={}, protocol={}, runs={}, key={})",
      convert::repr(py, &self.inner.experiment)?,
      convert::repr(py, &self.inner.dataset)?,
      convert::repr(py, self.inner.protocol.name())?,
      self.inner.runs.len(),
      convert::repr(py, short(&self.inner.key.to_hex()))?
    ))
  }

  /// The plan as HTML for a notebook: each run's state and its held-out score bar.
  ///
  /// The bars are drawn by the dashboard's own score-bar component, with its refusals.
  ///
  /// Returns:
  ///     The HTML.
  #[pyo3(name = "_repr_html_")]
  fn repr_html(&self, py: Python<'_>) -> PyResult<String> {
    let (store, plan) = (self.store.clone(), Arc::clone(&self.inner));

    py.detach(move || crate::dash::html::plan(&store, &plan))
      .map_err(crate::runs::to_py_runs)
  }
}

/// Plans an experiment of the enclosing workspace's catalogue on a dataset: every run's key; nothing trains.
///
/// Planning builds or finds every input a run reads (views, fits, text targets) and publishes the plan, so the keys
/// are those `the train plan` prints for the same selection. The text model is the registry's, found from the working
/// directory, and text targets are computed on `flex`. The interpreter is free meanwhile, and Ctrl-C stops the
/// planning.
///
/// Args:
///     store: The store the dataset lives in.
///     experiment: The experiment, by its name in the catalogue.
///     dataset: The dataset, by id.
///     arms: The arms, by name; every arm when None.
///     folds: The folds, by held-out subject; every fold of the protocol on the dataset when None.
///     seeds: The seeds, among the experiment's; all of them when None.
///     cancel: Stops the planning when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The plan.
///
/// Raises:
///     TrainError: The catalogue has no such experiment, arm, fold or seed, or the dataset lacks what it needs.
///     ModelError: The registry does not read, or lacks the recipe's text model.
///     ComputeError: The CPU device cannot be opened.
///     StoreError: The store failed.
///     KeyboardInterrupt: The planning was interrupted.
///
/// Example:
///     >>> [run.held_out for run in train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])][:2]
///     ['S1', 'S2']
#[pyfunction]
#[pyo3(signature = (
  store, experiment, dataset, *,
  arms: "typing.Sequence[str] | None" = None,
  folds: "typing.Sequence[str] | None" = None,
  seeds: "typing.Sequence[int] | None" = None,
  cancel = None
))]
#[expect(
  clippy::too_many_arguments,
  reason = "each is one argument of the Python call, besides the interpreter"
)]
pub(crate) fn plan(
  py: Python<'_>,
  store: &PyStore,
  experiment: &str,
  dataset: &str,
  arms: Option<Vec<String>>,
  folds: Option<Vec<String>>,
  seeds: Option<Vec<u64>>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Py<PyPlan>> {
  let body = planning(store, experiment, dataset, arms, folds, seeds)?;

  Ok(run_body(py, "train-plan", &job_cancel(cancel.map(Bound::get)), body)?.extract(py)?)
}

/// Starts `plan` and returns its `Task` at once: the planning runs on a Task thread.
///
/// It takes `plan`'s arguments and its result is `plan`'s, from the running loop. Fire `cancel` to stop it.
///
/// Args:
///     store: The store the dataset lives in.
///     experiment: The experiment, by its name in the catalogue.
///     dataset: The dataset, by id.
///     arms: The arms, by name; every arm when None.
///     folds: The folds, by held-out subject; every fold of the protocol on the dataset when None.
///     seeds: The seeds, among the experiment's; all of them when None.
///     cancel: Stops the planning when fired.
///
/// Returns:
///     The Task, whose result is the `Plan`.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
///     StoreError: The store's compute area cannot be created.
#[pyfunction]
#[pyo3(signature = (
  store, experiment, dataset, *,
  arms: "typing.Sequence[str] | None" = None,
  folds: "typing.Sequence[str] | None" = None,
  seeds: "typing.Sequence[int] | None" = None,
  cancel = None
))]
#[expect(
  clippy::too_many_arguments,
  reason = "each is one argument of the Python call, besides the interpreter"
)]
pub(crate) fn start_plan(
  py: Python<'_>,
  store: &PyStore,
  experiment: &str,
  dataset: &str,
  arms: Option<Vec<String>>,
  folds: Option<Vec<String>>,
  seeds: Option<Vec<u64>>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = planning(store, experiment, dataset, arms, folds, seeds)?;

  start_thread(py, "train-plan", job_cancel(cancel.map(Bound::get)), body)
}

/// The body of `plan` and `start_plan`, the process's settings read on the calling thread.
///
/// The catalogue and the registry are read while the CPU device opens beside them.
///
/// # Errors
///
/// `StoreError` if the store's compute area cannot be created.
fn planning(
  store: &PyStore,
  experiment: &str,
  dataset: &str,
  arms: Option<Vec<String>>,
  folds: Option<Vec<String>>,
  seeds: Option<Vec<u64>>,
) -> PyResult<impl FnOnce(&Cancel) -> PyResult<Deliver> + Send + 'static> {
  let store = store.inner.clone();
  let options = PlanOptions {
    arms,
    folds,
    seeds,
    ..PlanOptions::default()
  };
  let (experiment, dataset) = (experiment.to_owned(), dataset.to_owned());
  let settings = settings_of(&store)?;

  Ok(move |watch: &Cancel| -> PyResult<Deliver> {
    // Text targets are computed on Flex under this process's runtime settings, whatever device trains later.
    let (compute, (catalog, registry)) =
      the::train::host::resolve_beside(Some(the::compute::DeviceSpec::FLEX), &settings, || {
        let catalog = found().map_err(Beside)?;
        let registry = Registry::find().map_err(|error| Beside(to_py_model(error)))?;

        Ok::<_, Beside>((catalog, registry))
      })
      .map_err(PyErr::from)?;
    let provider = Provider::new(registry).with_compute(compute);

    let plan = the::train::plan(&store, &catalog, &experiment, &dataset, &options, &provider, watch)
      .map_err(to_py_train_error)?;

    Ok(Box::new(move |py| {
      let plan = PyPlan {
        inner: Arc::new(plan),
        store,
      };

      Ok(Py::new(py, plan)?.into_any())
    }))
  })
}
