//! The run matrix: one worker process per device on one store. Two Flex workers finish a four-run plan of the demo
//! catalogue with no run trained twice, a second launch over the finished plan trains nothing and reports every run
//! as a hit, and a matrix whose disk bound does not fit the free space refuses to start. A worker with more folds
//! than slots holds at most one resident arena per slot, and no two folds share one. A summary of a plan whose runs
//! are not finished names every cell it could not score.
//!
//! The workers are this test binary started again through a small shell script that stands in for `the train
//! worker`: it receives the launcher's arguments as the binary would.

#![cfg(unix)]

use std::collections::BTreeSet;
use std::error::Error;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use burn::module::Module;
use the_nn::config::ModelConfig;
use the_nn::cost::ClosedForm;
use the_nn::harmonics::MontageBasis;
use the_nn::model::Model;
use the_store::{BoxError, Cancel, Key, Store};
use the_train::catalog::Catalog;
use the_train::error::TrainError;
use the_train::matrix::{ArenaTally, Fleet, MatrixError, StateSizes, WorkOptions, WorkOutcome, bound, matrix, work};
use the_train::recipe::{Exec, FeedMode};
use the_train::testing::{HASHED_DIM, HashedText, demo_catalogue, demo_plan_options, test_compute};
use the_train::{Plan, plan};
use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider};
use the_view::{View, testing};

type TestResult = Result<(), Box<dyn Error>>;

/// The launcher's arguments, as the stand-in for `the train worker` hands them to the child.
const ARGS: &str = "MATRIX_TEST_ARGS";

/// The store the test planned on, which the launcher must name to the child.
const STORE: &str = "MATRIX_TEST_STORE";

/// The folder the child writes its outcome into.
const OUT: &str = "MATRIX_TEST_OUT";

/// A store holding `cap_readers` as `demo`, and the `base` plan of the demo experiment over its first `folds` folds
/// and `seeds`, planned with `HashedText`.
fn planned(root: &Path, folds: usize, seeds: &[u64]) -> Result<(Store, Plan), Box<dyn Error>> {
  let store = Store::open(root)?;
  testing::cap_readers(&store, "demo")?;

  let catalog = Catalog::read(&demo_catalogue())?;
  let options = demo_plan_options(&store, &catalog, folds, seeds, false, false)?;
  let plan = plan(&store, &catalog, "demo", "demo", &options, &HashedText, &Cancel::new())?;

  Ok((store, plan))
}

/// A stand-in for `the train worker` in `dir`: a script that starts this test binary's child test with the
/// launcher's arguments, the store and the outcome folder in its environment.
fn stand_in(dir: &Path, store: &Path, out: &Path) -> Result<PathBuf, Box<dyn Error>> {
  let exe = std::env::current_exe()?;
  let script = dir.join("worker.sh");
  let text = format!(
    "#!/bin/sh\n{ARGS}=\"$*\" {STORE}='{}' {OUT}='{}' THE_NO_DOTENV=1 exec '{}' a_worker_started_by_the_matrix \
     --exact --nocapture --test-threads=1\n",
    store.display(),
    out.display(),
    exe.display()
  );

  std::fs::write(&script, text)?;
  std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))?;

  Ok(script)
}

/// The value after `flag` in the launcher's arguments.
fn argument<'a>(args: &[&'a str], flag: &str) -> Result<&'a str, Box<dyn Error>> {
  args
    .iter()
    .position(|arg| *arg == flag)
    .and_then(|at| args.get(at + 1))
    .copied()
    .ok_or_else(|| format!("no {flag} among {args:?}").into())
}

/// The outcomes the workers wrote into `out`.
fn outcomes(out: &Path) -> Result<Vec<WorkOutcome>, Box<dyn Error>> {
  let mut outcomes = Vec::new();

  for entry in std::fs::read_dir(out)? {
    outcomes.push(serde_json::from_slice(&std::fs::read(entry?.path())?)?);
  }

  Ok(outcomes)
}

#[test]
fn a_worker_started_by_the_matrix() -> TestResult {
  // Run as a test of its own, the child does nothing: it works only when the stand-in starts it.
  let Ok(args) = std::env::var(ARGS) else { return Ok(()) };
  let args: Vec<&str> = args.split_whitespace().collect();

  assert_eq!(&args[..2], ["train", "worker"], "the launcher starts `train worker`");
  assert!(
    std::env::var("RAYON_NUM_THREADS").is_ok(),
    "the launcher sizes the host pool"
  );

  // The child opens the store its launcher names, which is the one the test planned on.
  let root = Path::new(argument(&args, "--store")?);
  assert!(
    root.is_absolute(),
    "the launcher names its store by an absolute path: {root:?}"
  );
  assert_eq!(root.canonicalize()?, Path::new(&std::env::var(STORE)?).canonicalize()?);
  assert!(
    !args.contains(&"--remote"),
    "a matrix off the tier starts its workers off it"
  );

  let store = Store::open(root)?;
  let key: Key = argument(&args, "--plan")?.parse()?;
  let owner = argument(&args, "--name")?.to_owned();
  // No `--slots` is the launcher leaving the count to the recipe's `exec.slots`.
  let slots: usize = match argument(&args, "--slots") {
    Ok(slots) => slots.parse()?,
    Err(_) => 0,
  };
  assert_eq!(argument(&args, "--device")?, "flex");

  let plan = Plan::read(&store, &key)?;
  let options = WorkOptions {
    slots,
    ..WorkOptions::new(owner.clone())
  };
  let outcome = work(&store, &plan, &test_compute()?, &options, &HashedText, &Cancel::new())?;

  std::fs::write(
    Path::new(&std::env::var(OUT)?).join(format!("{owner}.json")),
    serde_json::to_vec(&outcome)?,
  )?;

  Ok(())
}

#[test]
fn two_flex_workers_finish_a_four_run_plan_with_no_run_trained_twice_and_a_second_launch_is_all_hits() -> TestResult {
  let root = testing::tempdir()?;
  let out = root.path().join("out");
  std::fs::create_dir(&out)?;

  let (store, plan) = planned(&root.path().join("store"), 2, &[1, 2])?;
  assert_eq!(plan.runs.len(), 4, "two folds and two seeds of one arm");

  // No count: each worker follows the recipe's `auto`, one slot on Flex.
  let fleet = Fleet {
    devices: vec!["flex".to_owned(), "flex".to_owned()],
    slots: 0,
    remote: false,
    tier: None,
    exe: stand_in(root.path(), store.root(), &out)?,
    force: false,
    free_bytes: u64::MAX,
  };
  let first = matrix(&store, &plan, &fleet, &Exec::default(), &Cancel::new())?;

  assert!(first.hits.is_empty(), "nothing was finished before");
  assert_eq!(first.workers.len(), 2, "one worker per device");
  assert!(
    first.workers.iter().all(|worker| worker.code == Some(0)),
    "every worker ended well: {:?}",
    first.workers
  );

  let written = outcomes(&out)?;
  let trained: Vec<Key> = written.iter().flat_map(|outcome| outcome.finished.clone()).collect();
  let distinct: BTreeSet<Key> = trained.iter().copied().collect();
  let planned: BTreeSet<Key> = plan.runs.iter().map(|run| run.key).collect();

  assert_eq!(written.len(), 2, "both workers wrote their outcome");
  assert!(
    written.iter().all(|outcome| outcome.slots == 1),
    "auto trains one run at a time on Flex: {written:?}"
  );
  assert_eq!(trained.len(), distinct.len(), "no run was trained twice: {written:?}");
  assert_eq!(distinct, planned, "every run was trained by one of them");
  assert!(
    planned.iter().all(|key| store.contains(key)),
    "every record is published"
  );
  assert!(
    first
      .summary
      .iter()
      .all(|run| run.state == the_runs::list::State::Finished),
    "the listing shows every run finished"
  );

  // The same matrix again trains nothing.
  let second = matrix(&store, &plan, &fleet, &Exec::default(), &Cancel::new())?;

  assert_eq!(second.hits, plan.runs.iter().map(|run| run.key).collect::<Vec<_>>());
  assert!(second.workers.is_empty(), "no worker is started for a finished plan");
  assert!(second.bound.is_none(), "nothing is pending, so nothing is bounded");
  assert_eq!(outcomes(&out)?.len(), 2, "no worker wrote anything new");

  Ok(())
}

#[test]
fn a_matrix_refuses_to_start_when_the_disk_bound_exceeds_the_free_space() -> TestResult {
  let root = testing::tempdir()?;
  let (store, plan) = planned(&root.path().join("store"), 1, &[1])?;
  let exec = Exec::default();

  // The bound from the encoder's closed form at the hashed targets' width: two states a run before any run of the
  // plan has finished.
  let ModelConfig::Encoder(encoder) = plan.runs[0].spec.recipe.model.config() else {
    return Err("the demo recipe builds the encoder".into());
  };
  let sizes = StateSizes::of(encoder.with_text(HASHED_DIM as u64).params());
  let pending: Vec<_> = plan.runs.iter().collect();
  let found = bound(&store, &plan, &pending, &exec)?;

  assert_eq!(found.seconds, None, "no run of the plan has finished");
  assert_eq!(found.states, 2);
  assert_eq!(found.bytes, 2 * (sizes.full + sizes.weights));

  // A path that cannot start proves no worker was started: the refusal comes first.
  let fleet = Fleet {
    devices: vec!["flex".to_owned()],
    slots: 1,
    remote: false,
    tier: None,
    exe: root.path().join("no-such-worker"),
    force: false,
    free_bytes: found.bytes - 1,
  };
  let refused = matrix(&store, &plan, &fleet, &exec, &Cancel::new());

  match refused {
    Err(TrainError::Matrix(MatrixError::Disk { need, free, runs })) => {
      assert_eq!((need, free, runs), (found.bytes, found.bytes - 1, 1));
    }
    other => return Err(format!("not refused for the disk: {other:?}").into()),
  }

  assert!(!store.contains(&plan.runs[0].key), "nothing was trained");

  Ok(())
}

/// The channel count of the demo's cap.
const DEMO_CHANNELS: u32 = 4;

/// A windowed recipe's disk bound counts every value its states store, the constant harmonics included: it is held
/// to the tensors of the windowed model the run would train, counted on the built model, not to a closed form.
#[test]
fn the_disk_bound_of_a_windowed_recipe_counts_every_stored_value() -> TestResult {
  let root = testing::tempdir()?;
  let (store, plan) = planned(&root.path().join("store"), 1, &[1])?;
  let exec = Exec::default();

  let mut run = plan.runs[0].clone();
  run.spec.recipe = run
    .spec
    .recipe
    .with("model.kind", serde_json::json!("windowed"))?
    .with("model.channels", serde_json::json!(DEMO_CHANNELS))?;
  let found = bound(&store, &plan, &[&run], &exec)?;

  // The windowed model the run trains, built on the test device: `num_params` counts every collected tensor, the
  // constant harmonics included.
  let config = run.spec.recipe.model.config();
  let ModelConfig::Windowed(windowed) = &config else {
    return Err("the recipe builds the windowed model".into());
  };
  let names: Vec<String> = (0..DEMO_CHANNELS).map(|channel| format!("E{channel}")).collect();
  let xyz: Vec<[f64; 3]> = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]].to_vec();
  let montage = MontageBasis::from_positions(&names, &xyz, windowed.degree)?;
  let model = Model::build(&config, &montage, 500.0, HASHED_DIM, 1, &test_compute()?)?;
  let values = model.num_params() as u64;
  let sizes = StateSizes::of(values);

  // Four bytes a value; a full state holds the model and two optimiser moments, three tensors of that size, and a
  // `Weights` state the model alone. One pending run, two states of each before any run of the plan has finished:
  // 2 * (3 * 4 * n + 4 * n) bytes.
  assert_eq!(found.states, 2);
  assert_eq!(sizes.weights, 4 * values);
  assert_eq!(found.bytes, 2 * (3 * 4 * values + 4 * values));

  Ok(())
}

#[test]
fn a_worker_with_more_folds_than_slots_holds_one_arena_a_slot_and_no_two_folds_share_one() -> TestResult {
  let root = testing::tempdir()?;
  let (store, plan) = planned(root.path(), 3, &[1])?;
  assert_eq!(plan.runs.len(), 3, "three folds of one seed");

  let mut options = WorkOptions {
    slots: 2,
    ..WorkOptions::new("folds")
  };
  options.exec.feed = FeedMode::Resident;
  let outcome = work(&store, &plan, &test_compute()?, &options, &HashedText, &Cancel::new())?;

  assert_eq!(outcome.finished.len(), 3, "{outcome:?}");
  assert_eq!(
    outcome.arenas,
    ArenaTally {
      built: 3,
      shared: 0,
      unshared: 0,
      most_held: 2
    },
    "one arena a fold, never more than the two slots at once; the third fold's took the place of a finished one's"
  );

  Ok(())
}

#[test]
fn a_summary_of_a_plan_with_an_unfinished_run_names_that_cell() -> TestResult {
  let root = testing::tempdir()?;
  let (store, plan) = planned(root.path(), 2, &[1])?;
  assert_eq!(plan.runs.len(), 2, "two folds of one seed");

  let summary = the_train::summary(&store, &plan, "cross_reader", &Cancel::new())?;

  assert_eq!(
    summary.groups.len(),
    1,
    "the (arm, seed) is listed although nothing is scored"
  );
  let group = &summary.groups[0];
  assert!(group.summary.is_none());
  assert_eq!(group.cells(), 2);
  assert!(!summary.is_complete());

  let unscored: Vec<&str> = summary.unscored().map(|(_, cell)| cell.held_out.as_str()).collect();
  let planned: Vec<&str> = plan.runs.iter().map(|run| run.spec.held_out.as_str()).collect();
  assert_eq!(unscored, planned, "every unfinished cell is named, in plan order");
  assert!(
    summary
      .unscored()
      .all(|(_, cell)| cell.why == the_verdict::MissingReason::NoReport && cell.reason.contains("not finished")),
    "{summary:?}"
  );

  Ok(())
}

/// `HashedText`, counting how often its targets are resolved.
struct Counted(AtomicUsize);

impl TextProvider for Counted {
  fn spec(&self, model: &str) -> Result<serde_json::Value, BoxError> {
    HashedText.spec(model)
  }

  fn resolve(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    level: TextLevel,
    cancel: &Cancel,
  ) -> Result<TextHandle, BoxError> {
    self.0.fetch_add(1, Ordering::Relaxed);

    HashedText.resolve(store, view, model, level, cancel)
  }
}

#[test]
fn a_plan_resolves_one_datasets_text_targets_once_for_all_its_folds_and_seeds() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  testing::cap_readers(&store, "demo")?;

  let catalog = Catalog::read(&demo_catalogue())?;
  let options = demo_plan_options(&store, &catalog, 3, &[1, 2], false, false)?;
  let counted = Counted(AtomicUsize::new(0));
  let planned = plan(&store, &catalog, "demo", "demo", &options, &counted, &Cancel::new())?;
  let again = plan(&store, &catalog, "demo", "demo", &options, &HashedText, &Cancel::new())?;

  assert_eq!(planned.runs.len(), 6, "three folds, two seeds");
  assert_eq!(
    counted.0.load(Ordering::Relaxed),
    1,
    "one resolve for every run of the plan"
  );
  assert_eq!(
    planned.runs.iter().map(|run| run.key).collect::<Vec<_>>(),
    again.runs.iter().map(|run| run.key).collect::<Vec<_>>(),
    "the run keys are the ones a resolve per run gives"
  );

  Ok(())
}
