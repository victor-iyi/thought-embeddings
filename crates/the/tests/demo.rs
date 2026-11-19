//! `demo_workspace` writes a workspace whose catalogue parses and whose datasets meet what each experiment needs,
//! whose `tiny-bert` files verify against sizes and hashes measured from their bytes, in which a plan of each
//! experiment and its one run finish with the real text provider; a second call changes nothing, and nothing is
//! written outside the workspace.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;
use std::sync::OnceLock;

use the::compute::{Compute, Settings};
use the::hub::Registry;
use the::ir::Requirement;
use the::store::{Cancel, Store};
use the::testing::{DemoWorkspace, demo_workspace};
use the::text::Provider;
use the::train::{Catalog, Exec, Outcome, PlanOptions};
use the::view::View;

type TestResult = Result<(), Box<dyn Error>>;

/// A demo workspace in a fresh folder, which goes with the returned directory.
fn demo() -> Result<(tempfile::TempDir, DemoWorkspace), Box<dyn Error>> {
  let dir = tempfile::tempdir()?;
  let made = demo_workspace(&dir.path().join("demo"))?;

  Ok((dir, made))
}

/// The device the runs train on: Flex, set up once per process with its tuning state under the workspace's
/// `res/tmp`, as every test binary of the workspace keeps it.
fn compute() -> Result<Compute, Box<dyn Error>> {
  /// The process's device, or why it could not be opened.
  static COMPUTE: OnceLock<Result<Compute, String>> = OnceLock::new();

  let resolved = COMPUTE.get_or_init(|| {
    let workspace = the::store::find_workspace(Path::new(env!("CARGO_MANIFEST_DIR")))
      .ok_or_else(|| "the facade is not inside a workspace".to_owned())?;
    let tuning = workspace.join(the::store::RES_DIR).join("tmp").join("the-demo-compute");

    Compute::resolve(Some("flex"), &Settings::in_dir(&tuning)).map_err(|error| error.to_string())
  });

  Ok(resolved.clone()?)
}

/// The tasks each experiment of the demo catalogue runs on, as its catalogue lists them.
fn tasks<'a>(catalog: &'a Catalog, experiment: &str, dataset: &str) -> Result<Vec<&'a str>, Box<dyn Error>> {
  Ok(
    catalog
      .experiment(experiment)?
      .tasks
      .get(dataset)
      .ok_or("the experiment lists its tasks")?
      .iter()
      .map(String::as_str)
      .collect(),
  )
}

#[test]
fn the_catalogue_of_a_demo_parses_and_each_dataset_meets_its_experiment() -> TestResult {
  let (_dir, made) = demo()?;
  let catalog = Catalog::load(&made.root)?;
  let store = Store::open(&made.store)?;

  for (experiment, dataset) in [(made.experiment, made.dataset), (made.trials, made.trials)] {
    let entry = catalog.experiment(experiment)?;
    let required: Vec<Requirement> = entry
      .requires
      .iter()
      .map(|text| serde_json::from_value(serde_json::json!(text)))
      .collect::<Result<_, _>>()?;
    let view = View::open(&store, dataset)?;

    assert!(
      view.dataset().index().unmet(&required).is_empty(),
      "{dataset} meets what {experiment} requires"
    );
  }

  Ok(())
}

#[test]
fn the_registry_of_a_demo_finds_tiny_bert_and_its_files_verify() -> TestResult {
  let (_dir, made) = demo()?;
  let registry = Registry::load(&made.root)?;
  let entry = registry.get(made.model)?;
  let store = Store::open(&made.store)?;

  assert_eq!(entry.source.files.len(), 3, "the weights, the config and the tokeniser");

  let verified = the::hub::verify(&store, entry, &Cancel::new())?;

  assert!(
    verified.complete(),
    "every file is in the store and verifies: {verified:?}"
  );

  Ok(())
}

#[test]
fn a_second_demo_workspace_on_the_same_folder_publishes_nothing_new() -> TestResult {
  let (_dir, made) = demo()?;
  let store = Store::open(&made.store)?;
  let before: BTreeSet<_> = store.keys()?.into_iter().collect();
  let registry = std::fs::read(made.root.join("models/registry.toml"))?;

  let again = demo_workspace(&made.root)?;
  let after: BTreeSet<_> = store.keys()?.into_iter().collect();

  assert_eq!(again, made);
  assert_eq!(before, after, "no artifact was published");
  assert_eq!(
    std::fs::read(made.root.join("models/registry.toml"))?,
    registry,
    "the registry holds the same bytes"
  );

  Ok(())
}

/// Set only in a child process this binary started: the root to write a demo workspace at.
const CHILD: &str = "DEMO_TEST_CHILD";

/// The names in `dir`, sorted.
fn names(dir: &Path) -> Result<Vec<std::ffi::OsString>, Box<dyn Error>> {
  let mut names: Vec<_> = std::fs::read_dir(dir)?
    .map(|entry| entry.map(|entry| entry.file_name()))
    .collect::<Result<_, _>>()?;
  names.sort();

  Ok(names)
}

#[test]
fn nothing_is_written_outside_the_demo_workspace() -> TestResult {
  // In the child: write the workspace, nothing else.
  if let Ok(root) = std::env::var(CHILD) {
    demo_workspace(Path::new(&root))?;

    return Ok(());
  }

  // The child's temporary folder, home and caches are empty folders of their own, watched after it exits.
  let dir = tempfile::tempdir()?;
  let (tmp, home, parent) = (
    dir.path().join("tmp"),
    dir.path().join("home"),
    dir.path().join("parent"),
  );

  for folder in [&tmp, &home, &parent] {
    std::fs::create_dir_all(folder)?;
  }

  let root = parent.join("demo");
  let status = std::process::Command::new(std::env::current_exe()?)
    .args([
      "nothing_is_written_outside_the_demo_workspace",
      "--exact",
      "--test-threads=1",
    ])
    .env(CHILD, &root)
    .env("TMPDIR", &tmp)
    .env("HOME", &home)
    .env("XDG_CACHE_HOME", home.join("cache"))
    .env("XDG_DATA_HOME", home.join("data"))
    .env("THE_NO_DOTENV", "1")
    .env_remove("THE_STORE")
    .env_remove("THE_STORE_REMOTE")
    .stdout(std::process::Stdio::null())
    .stderr(std::process::Stdio::null())
    .status()?;

  assert!(status.success(), "the child wrote the workspace: {status}");
  assert_eq!(names(&parent)?, ["demo"], "nothing beside the workspace");
  assert_eq!(
    names(&tmp)?,
    Vec::<std::ffi::OsString>::new(),
    "nothing in the temporary folder"
  );
  assert_eq!(
    names(&home)?,
    Vec::<std::ffi::OsString>::new(),
    "nothing in the home folder or its caches"
  );
  assert!(
    root.join(the::store::RES_DIR).join("store").is_dir(),
    "the store is the workspace's"
  );

  Ok(())
}

/// Plans `experiment` on `dataset` in the demo workspace, one fold and seed 1, with the real text provider, and runs
/// the plan's one run to its record.
fn plan_and_run(made: &DemoWorkspace, experiment: &str, dataset: &str) -> TestResult {
  let catalog = Catalog::load(&made.root)?;
  let store = Store::open(&made.store)?;
  let compute = compute()?;
  let provider = Provider::new(Registry::load(&made.root)?).with_compute(compute.clone());
  let cancel = Cancel::new();

  let recipe = catalog.recipe(experiment, None)?;
  let first = View::open(&store, dataset)?
    .tasks(&tasks(&catalog, experiment, dataset)?)?
    .splits(&catalog.protocol("loso")?.split(&recipe)?)?
    .folds()
    .first()
    .map(|fold| fold.held_out.clone())
    .ok_or("a fold")?;
  let options = PlanOptions {
    arms: Some(vec!["base".to_owned()]),
    folds: Some(vec![first]),
    seeds: Some(vec![1]),
    ..PlanOptions::default()
  };

  let plan = the::train::plan(&store, &catalog, experiment, dataset, &options, &provider, &cancel)?;
  assert_eq!(plan.runs.len(), 1, "one arm, one fold, one seed");

  let outcome = the::train::run(
    &store,
    &plan.runs[0].spec,
    &compute,
    &Exec::default(),
    &provider,
    None,
    &cancel,
  )?;

  assert!(matches!(outcome, Outcome::Finished(_)), "{experiment}: {outcome:?}");
  assert!(
    store.contains(&plan.runs[0].key),
    "{experiment}: the record is published"
  );

  Ok(())
}

#[test]
fn a_plan_of_demo_and_its_one_run_finish_with_the_real_text_provider() -> TestResult {
  let (_dir, made) = demo()?;

  plan_and_run(&made, made.experiment, made.dataset)
}

#[test]
fn a_plan_of_demo_trials_and_its_one_run_finish_with_the_real_text_provider() -> TestResult {
  let (_dir, made) = demo()?;

  plan_and_run(&made, made.trials, made.trials)
}
