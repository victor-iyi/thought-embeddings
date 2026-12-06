//! `_train_demo`: the package's own tests train one run of a demo workspace to its end, so the calls that read a
//! finished run have one. Not part of the public API.

use pyo3::prelude::*;
use the::compute::Compute;
use the::hub::Registry;
use the::store::Cancel;
use the::text::Provider;
use the::train::{Catalog, Outcome, PlanOptions};

use super::refuse;
use crate::cancel::run_cancellable;
use crate::compute::{DeviceName, process_settings, to_py_compute};
use crate::models::to_py_model;
use crate::store::PyStore;
use crate::train::to_py_train_as;

/// Plans an experiment of the enclosing workspace's catalogue and trains its first run to its end; for tests.
///
/// The plan is the catalogue's whole plan of the experiment on the dataset; its first run (first arm, fold and seed)
/// trains under its recipe's own execution settings with the registry's text encoder. A run already finished is
/// found, not trained again. The interpreter is free meanwhile, and Ctrl-C stops the run.
///
/// Args:
///     store: The store the dataset lives in, and the run goes to.
///     experiment: The catalogue's experiment.
///     dataset: The dataset it is planned on.
///     device: The device, as `compute.resolve` takes it.
///
/// Returns:
///     The finished run's key, as 64 hex characters.
///
/// Raises:
///     NnError: The experiment cannot be planned, or the run ended without finishing.
///     ModelError: No workspace encloses the working directory, or its registry does not read.
///     ComputeError: The device name does not parse, or names no device here.
///     StoreError: The store failed.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> len(_native.nn._train_demo(store, 'demo', 'demo', device='flex'))
///     64
#[pyfunction(name = "_train_demo")]
#[pyo3(signature = (store, experiment, dataset, *, device = DeviceName::AUTO))]
pub(crate) fn train_demo(
  py: Python<'_>,
  store: &PyStore,
  experiment: &str,
  dataset: &str,
  device: DeviceName,
) -> PyResult<String> {
  let store = store.inner.clone();
  let settings = process_settings(Some(&store)).map_err(to_py_compute)?;
  let (experiment, dataset) = (experiment.to_owned(), dataset.to_owned());
  let cancel = Cancel::new();
  let watch = cancel.clone();

  run_cancellable(
    py,
    "train-demo",
    &cancel,
    std::convert::identity,
    move || -> PyResult<String> {
      let compute = Compute::resolve(Some(device.0), &settings).map_err(to_py_compute)?;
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
      let first = plan
        .runs
        .first()
        .ok_or_else(|| refuse(format!("the plan of {experiment} on {dataset} has no run")))?;

      let outcome = the::train::run(
        &store,
        &first.spec,
        &compute,
        &first.spec.recipe.exec,
        &provider,
        None,
        &watch,
      )
      .map_err(|error| to_py_train_as(error, refuse))?;

      match outcome {
        Outcome::Finished(run) | Outcome::Hit(run) => Ok(run.key().to_hex()),
        Outcome::Stopped { unit, .. } => Err(refuse(format!(
          "the demo run stopped at unit {unit} before it finished; call `_train_demo` again to continue it"
        ))),
        Outcome::Busy(_) => Err(refuse(
          "another process is training the demo run now; wait for it to finish, then call `_train_demo` again"
            .to_owned(),
        )),
        Outcome::Superseded(_) => Err(refuse(
          "another writer published the demo run first; call `_train_demo` again to use its run".to_owned(),
        )),
      }
    },
  )
}
