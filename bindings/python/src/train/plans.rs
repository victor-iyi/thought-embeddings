//! Plans: an experiment's runs on a dataset, each with its key, and the call that makes one.

use std::sync::Arc;

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use the::compute::Compute;
use the::hub::Registry;
use the::store::{Cancel, Store};
use the::text::Provider;
use the::train::{Plan, PlanOptions, PlannedRun};

use super::launch::settings_of;
use super::specs::{PyRunSpec, Spec, found};
use super::to_py_train_error;
use crate::cancel::run_cancellable;
use crate::compute::to_py_compute;
use crate::convert;
use crate::models::to_py_model;
use crate::store::PyStore;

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
  fn protocol(&self) -> String {
    self.inner.protocol.clone()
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
      .ok_or_else(|| PyIndexError::new_err(format!("run {index} of {count}")))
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
      convert::repr(py, &self.inner.protocol)?,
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
  seeds: "typing.Sequence[int] | None" = None
))]
pub(crate) fn plan(
  py: Python<'_>,
  store: &PyStore,
  experiment: &str,
  dataset: &str,
  arms: Option<Vec<String>>,
  folds: Option<Vec<String>>,
  seeds: Option<Vec<u64>>,
) -> PyResult<PyPlan> {
  let store = store.inner.clone();
  let options = PlanOptions {
    arms,
    folds,
    seeds,
    ..PlanOptions::default()
  };
  let (experiment, dataset) = (experiment.to_owned(), dataset.to_owned());
  let cancel = Cancel::new();
  let watch = cancel.clone();
  let planner = store.clone();

  let settings = settings_of(&store)?;

  let plan = run_cancellable(py, "train-plan", &cancel, std::convert::identity, move || {
    let catalog = found()?;
    // Text targets are computed on Flex under this process's runtime settings, whatever device trains later.
    let compute = Compute::resolve(Some("flex"), &settings).map_err(to_py_compute)?;
    let provider = Provider::new(Registry::find().map_err(to_py_model)?).with_compute(compute);

    the::train::plan(&planner, &catalog, &experiment, &dataset, &options, &provider, &watch).map_err(to_py_train_error)
  })?;

  Ok(PyPlan {
    inner: Arc::new(plan),
    store,
  })
}
