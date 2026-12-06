//! `run` and `matrix`: training on a thread of the extension, the interpreter released, Ctrl-C a stop.
//!
//! Both start a [`Job`] and hand back [`PyRun`] handles at once when `wait` is false; the notebook stays free while
//! the job's thread trains. With `wait`, they wait on the job as `Run.wait` does: Ctrl-C stops the run, which
//! publishes its state, and then `KeyboardInterrupt` is raised. Calling the same thing again continues the run.

use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyMapping;
use serde_json::Value;
use the::compute::{Compute, ComputeError, DeviceSpec, Settings};
use the::hub::Registry;
use the::runs::event::Origin;
use the::store::Store;
use the::text::Provider;
use the::train::matrix::WorkOptions;
use the::train::{Outcome, RunSpec};

use super::plans::{PyPlan, PyPlannedRun};
use super::recipe::json_of;
use super::specs::{PyRunSpec, Spec};
use super::{Beside, refuse, to_py_train_error};
use crate::compute::{DeviceName, process_settings, to_py_compute};
use crate::convert::quoted;
use crate::models::to_py_model;
use crate::runs::job::{Ended, Job, Started};
use crate::runs::{Known, PyRun};
use crate::store::PyStore;
use crate::task::watch_job;
use crate::view::{Given, record_hint};

record_hint!(ExecHint, "thought_embeddings.train", "ExecChanges");

/// The `exec` changes a call asked for, as dotted paths and values (`exec.checkpoint.secs` = 60).
///
/// # Errors
///
/// `TypeError` when `exec` is not a mapping or a value JSON cannot hold; `ValueError` for a path outside `exec`.
fn changes(py: Python<'_>, exec: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<(String, Value)>> {
  let Some(exec) = exec else {
    return Ok(Vec::new());
  };

  let exec = exec
    .cast::<PyMapping>()
    .map_err(|_| PyTypeError::new_err("exec must be a mapping of `exec.*` paths to values, as Exec writes it"))?;
  let mut found = Vec::new();

  for item in exec.items()?.iter() {
    let (path, value): (String, Bound<'_, PyAny>) = item.extract()?;

    if !path.starts_with("exec.") {
      return Err(PyValueError::new_err(format!(
        "exec got {}: only `exec.*` paths change how a run executes; change the others on the recipe \
         (`Recipe.replace`)",
        quoted(&path)
      )));
    }

    found.push((path, json_of(py, &value)?));
  }

  Ok(found)
}

/// `spec` with `changes` applied.
///
/// # Errors
///
/// The library's error when a change does not apply, as a Python exception.
fn executed(mut spec: RunSpec, changes: &[(String, Value)]) -> PyResult<RunSpec> {
  for (path, value) in changes {
    spec = spec.with_set(path, value.clone()).map_err(to_py_train_error)?;
  }

  Ok(spec)
}

/// The device `requested` names, opened while the registry is read beside it.
///
/// # Errors
///
/// The registry's error, else the device's.
fn device_and_registry(
  requested: Result<DeviceSpec, ComputeError>,
  settings: &Settings,
) -> PyResult<(Compute, Registry)> {
  let reads = || Registry::find().map_err(|error| Beside(to_py_model(error)));

  // A recipe's name that does not parse is the device's error, so the read's error still wins over it.
  let requested = match requested {
    Ok(DeviceSpec::Auto) => None,
    Ok(requested) => Some(requested),
    Err(error) => {
      reads()?;

      return Err(to_py_compute(error));
    }
  };
  let opened = the::train::host::resolve_beside(requested, settings, reads);

  Ok(opened?)
}

/// Starts training `spec` in `store` on a thread: the inputs prepared, the key said, the run trained to its record or
/// a stop, and a finished run evaluated when `evaluate`.
///
/// The job is watched, so the process's exit stops it and waits for it.
///
/// # Errors
///
/// `RuntimeError` if the thread cannot be started; everything else is the job's end.
pub(crate) fn launch(
  store: Store,
  spec: Spec,
  changes: Vec<(String, Value)>,
  device: DeviceName,
  evaluate: bool,
  settings: Settings,
) -> PyResult<Arc<Job>> {
  let watched = store.clone();

  let job = Job::spawn("train", move |job, cancel| {
    let mut spec = executed(spec.resolve(&store)?, &changes)?;
    let DeviceName(device) = device;
    let auto = matches!(device, DeviceSpec::Auto);
    let requested = if auto {
      spec.recipe.exec.device.spec()
    } else {
      Ok(device)
    };

    let (compute, registry) = device_and_registry(requested, &settings)?;

    // The device opened, so its name reads.
    if !auto {
      spec.recipe.exec.device = device.to_string().parse().map_err(to_py_compute)?;
    }

    let provider = Provider::new(registry).with_compute(compute.clone());
    // The inputs are prepared once: their key names the job, and the same inputs train it.
    let prepared = the::train::contrastive::prepare_run(&store, &spec, &provider, cancel).map_err(to_py_train_error)?;
    let key = prepared.key();

    job.start(Started {
      key,
      name: spec.name(),
      recipe: spec.recipe.clone(),
    });

    let outcome =
      the::train::contrastive::run_prepared(&store, &prepared, &compute, &spec.recipe.exec, cancel, |lifecycle| {
        lifecycle.with_probe(the::dash::probe::system()).with_evaluate(evaluate)
      })
      .map_err(to_py_train_error)?;

    match outcome {
      Outcome::Finished(finished) | Outcome::Hit(finished) => {
        if evaluate {
          the::train::evaluate(&store, &finished, &compute, cancel).map_err(to_py_train_error)?;
        }

        Ok(Ended::Finished)
      }
      Outcome::Stopped { .. } => Ok(Ended::Stopped),
      refused @ (Outcome::Busy(_) | Outcome::Superseded(_)) => Err(refuse(refused.refusal(&key).unwrap_or_default())),
    }
  })?;

  // Every caller holds the interpreter, so this attach finds it already held.
  Python::attach(|py| watch_job(py, &job, &watched));

  Ok(job)
}

/// The spec a `run` call was given: a `RunSpec` or a `PlannedRun`.
///
/// # Errors
///
/// `TypeError` for anything else.
fn spec_of(spec: &Bound<'_, PyAny>) -> PyResult<Spec> {
  if let Ok(spec) = spec.cast::<PyRunSpec>() {
    return Ok((*spec.get().inner).clone());
  }

  if let Ok(planned) = spec.cast::<PyPlannedRun>() {
    return Ok(Spec::Ready(planned.get().inner.spec.clone()));
  }

  Err(PyTypeError::new_err("spec must be a RunSpec or a PlannedRun"))
}

/// Trains one run: a planned run of the catalogue, or a scratch spec.
///
/// The run's inputs are built or found, its segments are found by their keys, and it trains on a thread of the
/// extension to its record or a stop, then (with `evaluate`) its held-out subject is scored once. The interpreter is
/// free meanwhile. Ctrl-C while waiting is a stop: the run finishes its update, publishes a state, and then
/// `KeyboardInterrupt` is raised; calling `run` again with the same spec continues it.
///
/// Args:
///     store: The store the dataset lives in, and the run goes to.
///     spec: A `PlannedRun` of a plan, or a `RunSpec` from `scratch`.
///     device: The device, as `compute.resolve` takes it; `auto` keeps the recipe's `exec.device`.
///     exec: Changes to how the run executes, as `exec.*` paths and values (what `Exec` writes); none move a key.
///     evaluate: Whether a finished run is scored on its held-out subject.
///     wait: Whether to wait for the run to end; when False the call returns once the run's key is known.
///
/// Returns:
///     The run.
///
/// Raises:
///     TrainError: The spec does not resolve, another process holds the run, or the run fails.
///     ComputeError: The device name does not parse, or names no device here.
///     ModelError: The registry does not read, or lacks the recipe's text model.
///     StoreError: The store failed.
///     KeyboardInterrupt: The wait was interrupted; the run stopped and kept its state.
///
/// Example:
///     >>> run = train.run(store, plan[0], device='flex')
///     >>> run.state
///     'finished'
#[pyfunction]
#[pyo3(signature = (
  store, spec, *, device = DeviceName::AUTO, exec = None, evaluate = true, wait = true
))]
pub(crate) fn run(
  py: Python<'_>,
  store: &PyStore,
  spec: &Bound<'_, PyAny>,
  device: DeviceName,
  exec: Option<Given<'_, ExecHint>>,
  evaluate: bool,
  wait: bool,
) -> PyResult<PyRun> {
  let spec = spec_of(spec)?;
  let exec = exec.map(|exec| exec.0);
  let changes = changes(py, exec.as_ref())?;
  let store = store.inner.clone();
  let settings = process_settings(Some(&store)).map_err(to_py_compute)?;

  let job = launch(store.clone(), spec, changes, device, evaluate, settings)?;
  job.wait_started(py)?;

  let Some(started) = job.started() else {
    // The job ended before it knew its key: its end is the error.
    return match job.ended(py) {
      Some(Err(error)) => Err(error),
      _ => Err(refuse("the run ended before its key was known")),
    };
  };

  // What the job trains: the spec with its `exec` changes and device, as the run's `open` line records it.
  let known = Known {
    name: started.name,
    recipe: started.recipe,
  };
  let run = PyRun::new(store, started.key, Some(known), Some(job));

  if wait {
    run.finish(py, None)?;
  }

  // The training thread queues its records; those it left reach Python before the call returns.
  crate::logging::drain(py);

  Ok(run)
}

/// Trains a plan with one worker per device, each on a thread of the extension.
///
/// Each worker walks the whole plan: runs finished here (or, with `remote`, on the tier) are hits, the others are
/// claimed and trained one after another (`slots` at a time) and evaluated. Workers share nothing but the store, so a
/// run is trained once. Ctrl-C while waiting stops every worker; each publishes its run's state, then
/// `KeyboardInterrupt` is raised, and the same call continues.
///
/// Args:
///     store: The store the plan lives in; with `remote`, opened with its tier.
///     plan: The plan.
///     devices: The devices, one worker each, as `compute.resolve` takes them.
///     slots: Runs each worker trains at once; None follows the recipe's `exec.slots`, whose `auto` starts at one
///         run and adds slots once the first run's peak shows how many the device holds.
///     remote: Whether the workers work through the store's tier: claims, inputs and finished runs there.
///     exec: Changes to how the runs execute, as `exec.*` paths and values; none move a key.
///     wait: Whether to wait for every worker to end.
///
/// Returns:
///     Every run of the plan, in plan order.
///
/// Raises:
///     TrainError: A worker failed, or a change does not apply.
///     ComputeError: A device name does not parse, or names no device here.
///     ModelError: The registry does not read.
///     StoreError: The store failed.
///     KeyboardInterrupt: The wait was interrupted; the runs stopped and kept their states.
///
/// Example:
///     >>> [run.state for run in train.matrix(store, plan, devices=['flex'])]
///     ['finished', 'finished', 'finished', 'finished', 'finished', 'finished']
#[pyfunction]
#[pyo3(signature = (
  store, plan, *, devices, slots = None, remote = false, exec = None, wait = true
))]
#[expect(
  clippy::too_many_arguments,
  reason = "the call's keyword options, as Python spells them"
)]
pub(crate) fn matrix(
  py: Python<'_>,
  store: &PyStore,
  plan: &PyPlan,
  devices: Vec<DeviceName>,
  slots: Option<usize>,
  remote: bool,
  exec: Option<Given<'_, ExecHint>>,
  wait: bool,
) -> PyResult<Vec<PyRun>> {
  if devices.is_empty() {
    return Err(PyValueError::new_err("a matrix needs at least one device"));
  }

  let exec = exec.map(|exec| exec.0);
  let changes = changes(py, exec.as_ref())?;
  let store = store.inner.clone();
  let settings = process_settings(Some(&store)).map_err(to_py_compute)?;
  let plan = Arc::clone(&plan.inner);

  // The workers run every planned run under one `exec`: the first run's, with the call's changes.
  let mut exec = plan.runs.first().map(|run| run.spec.recipe.clone());

  if let Some(mut recipe) = exec.take() {
    for (path, value) in &changes {
      recipe = recipe
        .with(path, value.clone())
        .map_err(|error| refuse(crate::error::with_causes(&error)))?;
    }

    exec = Some(recipe);
  }

  let exec = exec.map_or_default(|recipe| recipe.exec);
  let worked = (Arc::clone(&plan), store.clone());

  let job = Job::spawn("matrix", move |_, cancel| {
    let (plan, store) = worked;
    let host = the::runs::live::host_name();

    // One worker per device, each on its own thread; the scope joins them all before the job ends.
    let ends: Vec<PyResult<bool>> = std::thread::scope(|scope| {
      let workers: Vec<_> = devices
        .iter()
        .enumerate()
        .map(|(index, &DeviceName(device))| {
          let (plan, store, settings, exec) = (&plan, &store, &settings, &exec);

          scope.spawn(move || -> PyResult<bool> {
            let (compute, registry) = device_and_registry(Ok(device), settings)?;
            let provider = Provider::new(registry).with_compute(compute.clone());
            let options = WorkOptions {
              slots: slots.unwrap_or(0),
              remote,
              owner: format!("{host}-py{}-{index}-{device}", std::process::id()),
              exec: exec.clone(),
              evaluate: true,
            };

            let outcome =
              the::train::work(store, plan, &compute, &options, &provider, cancel).map_err(to_py_train_error)?;

            if let Some((run, why)) = outcome.failed.first() {
              return Err(refuse(format!("run {run} failed: {why}")));
            }

            Ok(outcome.stopped.is_some())
          })
        })
        .collect();

      workers
        .into_iter()
        .map(|worker| {
          worker
            .join()
            .unwrap_or_else(|_| Err(refuse("a matrix worker panicked")))
        })
        .collect()
    });

    let mut stopped = false;

    for end in ends {
      stopped |= end?;
    }

    Ok(if stopped { Ended::Stopped } else { Ended::Finished })
  })?;

  watch_job(py, &job, &store);

  let runs: Vec<PyRun> = plan
    .runs
    .iter()
    .map(|run| {
      let known = Known {
        name: run.name.clone(),
        recipe: run.spec.recipe.clone(),
      };

      PyRun::new(store.clone(), run.key, Some(known), Some(Arc::clone(&job)))
    })
    .collect();

  if wait && let Some(first) = runs.first() {
    first.finish(py, None)?;
  }

  crate::logging::drain(py);

  Ok(runs)
}

/// Who a control request from this package names.
pub(crate) const ORIGIN: Origin = Origin::Python;

/// The runtime settings a run trained from this process starts under: the first store's.
///
/// # Errors
///
/// `StoreError` if the store's compute area cannot be created.
pub(crate) fn settings_of(store: &Store) -> PyResult<Settings> {
  process_settings(Some(store)).map_err(to_py_compute)
}
