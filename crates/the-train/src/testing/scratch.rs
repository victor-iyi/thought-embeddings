//! Scratch runs on the synthetic datasets: the demo recipes as text, a `loso` protocol, a spec for one fold and
//! seed, and a device, so a test or an example trains one run with no catalogue and no plan; and the demo plan's
//! options, for the tests that do plan.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use the_compute::{Compute, Settings};
use the_ir::{Capability, Requirement};
use the_store::Store;
use the_view::View;

use crate::catalog::{Catalog, PlanOptions, Protocol, ProtocolName, Scope};
use crate::error::TrainError;
use crate::keys::RunSpec;
use crate::recipe::Recipe;

/// The demo recipe: tiny sizes, one epoch per sentence, length bands, three epochs.
pub const DEMO_RECIPE: &str = include_str!("../../tests/fixtures/demo/recipes/demo.toml");

/// The demo recipe on cued trials: no words, no gaze, class labels as the text, uniform batches.
pub const DEMO_TRIALS_RECIPE: &str = include_str!("../../tests/fixtures/demo/recipes/demo-trials.toml");

/// The demo catalogue's folder: the crate's `tests/fixtures/demo`.
#[must_use]
pub fn demo_catalogue() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/demo")
}

/// The workspace this crate is built in.
///
/// # Errors
///
/// [`std::io::ErrorKind::NotFound`] when the crate's folder is not inside a workspace.
pub fn workspace() -> Result<PathBuf, std::io::Error> {
  the_store::find_workspace(Path::new(env!("CARGO_MANIFEST_DIR")))
    .map(Path::to_path_buf)
    .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "the crate is inside no workspace"))
}

/// Builds the demo catalogue's two datasets in `store`: `cap_readers` as `demo` and `cap_trial_cohort` as
/// `demo-trials`.
///
/// # Errors
///
/// The IR's errors when a dataset cannot be written or published.
pub fn demo_stores(store: &Store) -> Result<(), the_ir::IrError> {
  the_view::testing::cap_readers(store, "demo")?;
  the_view::testing::cap_trial_cohort(store, "demo-trials")?;

  Ok(())
}

/// Leave one subject out, with two named validators and split seed 0: the demo catalogue's protocol.
#[must_use]
pub fn loso() -> Protocol {
  Protocol {
    name: ProtocolName::Loso,
    scope: Scope::Within,
    description: "Leave one subject out: train on the others, select on two of them, score the one left out".to_owned(),
    // A capability's own name always reads as a requirement of that one capability.
    requires: Requirement::parse(Capability::SubjectsMulti.name())
      .into_iter()
      .collect(),
    min_subjects: 4,
    validation: 2,
    split_seed: 0,
    percent: None,
    groups: None,
    default: false,
  }
}

/// [`loso`] holding out `percent` of the stimuli as well: the held-out subject reads them as the test, and the other
/// subjects' readings of them are kept out of training.
#[must_use]
pub fn loso_stimulus(percent: u8) -> Protocol {
  Protocol {
    name: ProtocolName::LosoStimulus,
    description: "Leave one subject and some stimuli out".to_owned(),
    percent: Some(percent),
    ..loso()
  }
}

/// The options of the demo experiment's plan on `store`'s dataset `demo` (both tasks): arm `base`, the held-out
/// subjects of its first `folds` folds under the catalogue's demo recipe, and `seeds`; pushed to the tier when
/// `remote`, its inputs too when `push_inputs`.
///
/// # Errors
///
/// The catalogue's error when it has no `demo` experiment, and the view's errors.
pub fn demo_plan_options(
  store: &Store,
  catalog: &Catalog,
  folds: usize,
  seeds: &[u64],
  remote: bool,
  push_inputs: bool,
) -> Result<PlanOptions, TrainError> {
  let recipe = catalog.recipe("demo", None)?;
  let held_out: Vec<String> = View::open(&store.without_tier(), "demo")?
    .tasks(&["listen", "read"])?
    .splits(&loso().split(&recipe)?)?
    .folds()
    .iter()
    .take(folds)
    .map(|fold| fold.held_out.clone())
    .collect();

  Ok(PlanOptions {
    arms: Some(vec!["base".to_owned()]),
    folds: Some(held_out),
    seeds: Some(seeds.to_vec()),
    remote,
    push_inputs,
    ..PlanOptions::default()
  })
}

/// A scratch run of `recipe` on dataset `dataset` of `store`, its `tasks`, holding out the subject of fold `fold`
/// under [`loso`], trained with `seed`.
///
/// # Errors
///
/// [`TrainError::Catalog`] for a recipe whose unit the view does not split by, and the view's errors; an index past
/// the folds is the view's request error.
pub fn scratch_spec(
  store: &Store,
  dataset: &str,
  tasks: &[&str],
  recipe: Recipe,
  fold: usize,
  seed: u64,
) -> Result<RunSpec, TrainError> {
  scratch_spec_under(store, dataset, tasks, recipe, loso(), (fold, seed))
}

/// [`scratch_spec`] under `protocol`, for fold and seed `(fold, seed)`.
///
/// # Errors
///
/// As [`scratch_spec`].
pub fn scratch_spec_under(
  store: &Store,
  dataset: &str,
  tasks: &[&str],
  recipe: Recipe,
  protocol: Protocol,
  (fold, seed): (usize, u64),
) -> Result<RunSpec, TrainError> {
  let splits = View::open(store, dataset)?
    .tasks(tasks)?
    .splits(&protocol.split(&recipe)?)?;
  let fold = splits.folds().get(fold).ok_or_else(|| {
    the_view::ViewError::Request(format!(
      "dataset {dataset} has {} folds, not {}",
      splits.folds().len(),
      fold + 1
    ))
  })?;

  let mut tasks: Vec<String> = tasks.iter().map(|&task| task.to_owned()).collect();
  tasks.sort();

  Ok(RunSpec {
    experiment: "scratch".to_owned(),
    arm: "base".to_owned(),
    scratch: true,
    recipe,
    dataset: dataset.to_owned(),
    tasks,
    protocol,
    held_out: fold.held_out.clone(),
    validation: fold.validation.clone(),
    seed,
  })
}

/// Flex, whatever `THE_DEVICE` says: the device of the tests that hold the feed, the objective and the optimiser to
/// Flex's own numbers. Resolved once per process, with its tuning state in the workspace's `res/tmp/the-train-flex`.
///
/// A binary that calls this never makes a device by hand (`Device::flex()`, `.autodiff()` on one): building a graph
/// reads the backend's configuration, which [`Compute::resolve`] must set first.
///
/// # Errors
///
/// Flex's error when it cannot be opened, or when this crate is not inside a workspace.
pub fn flex_compute() -> Result<&'static Compute, TrainError> {
  /// The process's Flex device, or why it could not be opened.
  static FLEX: OnceLock<Result<Compute, String>> = OnceLock::new();

  FLEX
    .get_or_init(|| resolved("flex", "the-train-flex"))
    .as_ref()
    .map_err(|reason| the_compute::error::ComputeError::Spec(reason.clone()).into())
}

/// The device a test trains on: `THE_DEVICE` when it is set, else Flex. The compute runtime is set up once per
/// process, with its tuning state in the workspace's `res/tmp/the-train-compute`, so every call gets the same device.
///
/// # Errors
///
/// The device's error when it cannot be opened, or when this crate is not inside a workspace.
pub fn test_compute() -> Result<Compute, TrainError> {
  /// The process's device, or why it could not be opened.
  static COMPUTE: OnceLock<Result<Compute, String>> = OnceLock::new();

  COMPUTE
    .get_or_init(|| {
      let named = the_store::env_var("THE_DEVICE").and_then(|value| value.into_string().ok());

      resolved(named.as_deref().unwrap_or("flex"), "the-train-compute")
    })
    .clone()
    .map_err(|reason| the_compute::error::ComputeError::Spec(reason).into())
}

// Each caller keeps its own static: a binary resolves once, and two resolutions with different settings in one
// process would fail.
/// Resolves the device `name` with its tuning state in the workspace's `res/tmp/<folder>`.
fn resolved(name: &str, folder: &str) -> Result<Compute, String> {
  let workspace = the_store::find_workspace(std::path::Path::new(env!("CARGO_MANIFEST_DIR")))
    .ok_or_else(|| "the-train is not inside a thought-embeddings workspace".to_owned())?;
  let tuning = workspace.join(the_store::RES_DIR).join("tmp").join(folder);

  let spec = name
    .parse()
    .map_err(|error: the_compute::ComputeError| error.to_string())?;

  Compute::resolve(Some(spec), &Settings::in_dir(&tuning)).map_err(|error| error.to_string())
}
