//! `warm`: one forward and backward pass at every distinct step shape of an experiment's plan, so a device's first
//! training steps do not pay for compiling and tuning its kernels.

use pyo3::prelude::*;
use the::compute::Compute;
use the::hub::Registry;
use the::store::Cancel;
use the::text::Provider;
use the::train::{Catalog, PlanOptions, WarmReport};

use super::{ComputeError, process_settings, to_py_compute};
use crate::cancel::run_cancellable;
use crate::convert::plain;
use crate::models::to_py_model;
use crate::store::PyStore;
use crate::train::to_py_train_as;

/// A message as a `ComputeError`.
fn refuse(message: String) -> PyErr {
  PyErr::new::<ComputeError, _>(message)
}

/// Warms a device for an experiment: one forward and one backward pass at every distinct step shape of one epoch.
///
/// The experiment is planned on the dataset as the catalogue says (every arm, fold and seed), and one run per distinct
/// recipe is warmed: the first the plan holds, its first fold and seed. The plan is published and pinned in the
/// store, as planning does. No optimiser step is taken and no state, segment or record of a run is stored; the inputs
/// a run reads are found, or made as its first start would make them. The catalogue and the registry are those of the
/// workspace enclosing the working directory. The interpreter is free meanwhile, and Ctrl-C stops between two steps.
///
/// Args:
///     store: The store the dataset and the plan live in.
///     experiment: The catalogue's experiment.
///     dataset: The dataset it is planned on.
///     device: The device, as `resolve` takes it.
///
/// Returns:
///     One record per run warmed: `run` (its name), `key`, `steps` (in the epoch read), `count` (distinct shapes),
///     `shapes` (each with its `tiles`, `words`, `rows`, `texts` and `first_ms`) and `total_ms`.
///
/// Raises:
///     ComputeError: The device name does not parse or names no device here, or the experiment cannot be planned
///         or run (an unknown experiment or dataset, a recipe the program cannot run).
///     ModelError: No workspace encloses the working directory, or its registry does not read.
///     StoreError: The store failed.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> [report['count'] > 0 for report in _native.compute.warm(store, 'demo', 'demo', device='flex')]
///     [True, True]
#[pyfunction]
#[pyo3(signature = (store, experiment, dataset, *, device = "auto") -> "list[dict[str, object]]")]
pub(crate) fn warm(
  py: Python<'_>,
  store: &PyStore,
  experiment: &str,
  dataset: &str,
  device: &str,
) -> PyResult<Py<PyAny>> {
  let store = store.inner.clone();
  let settings = process_settings(Some(&store)).map_err(to_py_compute)?;
  let (experiment, dataset, device) = (experiment.to_owned(), dataset.to_owned(), device.to_owned());
  let cancel = Cancel::new();
  let watch = cancel.clone();

  let reports = run_cancellable(py, "warm", &cancel, std::convert::identity, move || -> PyResult<_> {
    let compute = Compute::resolve(Some(&device), &settings).map_err(to_py_compute)?;
    let catalog = Catalog::find().map_err(|error| to_py_train_as(error, refuse))?;
    let provider = Provider::new(Registry::find().map_err(to_py_model)?).with_compute(compute.clone());

    let plan = the::train::plan(
      &store,
      &catalog,
      &experiment,
      &dataset,
      &PlanOptions::default(),
      &provider,
      &watch,
    )
    .map_err(|error| to_py_train_as(error, refuse))?;

    // One run after the other: they share the one device, and each pass is timed alone.
    the::train::warm_runs(&plan)
      .into_iter()
      .map(|run| {
        the::train::warm(&store, &run.spec, &compute, &run.spec.recipe.exec, &provider, &watch)
          .map_err(|error| to_py_train_as(error, refuse))
      })
      .collect::<PyResult<Vec<WarmReport>>>()
  })?;

  Ok(plain(py, &reports)?.unbind())
}
