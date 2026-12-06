//! Two slots train as one does; a worker without a tier is refused; an upload failure fails no run; other text-target bytes under the plan's key are refused.

use std::error::Error;
use std::sync::atomic::Ordering;

use the_runs::artifacts::{BILL, Bill, read_json};
use the_runs::testing::Watched;
use the_store::{Cancel, DirTier, Key, Store};
use the_train::catalog::Catalog;
use the_train::error::TrainError;
use the_train::matrix::{MatrixError, WorkOptions, work};
use the_train::testing::{HashedText, demo_catalogue, demo_plan_options, test_compute};
use the_train::{Plan, plan};
use the_view::testing;

use super::support::{Inexact, TestResult, planner, selected, through, tier_dir};

#[test]
fn two_slots_in_one_worker_give_the_same_weights_as_one_slot() -> TestResult {
  let mut digests = Vec::new();

  for slots in [1, 2] {
    let root = testing::tempdir()?;
    let store = Store::open(root.path())?;
    testing::cap_readers(&store, "demo")?;

    let catalog = Catalog::read(&demo_catalogue())?;
    let plan = plan(
      &store,
      &catalog,
      "demo",
      "demo",
      &demo_plan_options(&store, &catalog, 2, &[1], false, false)?,
      &HashedText,
      &Cancel::new(),
    )?;
    let options = WorkOptions {
      slots,
      ..WorkOptions::new("slots")
    };
    let outcome = work(&store, &plan, &test_compute()?, &options, &HashedText, &Cancel::new())?;

    assert_eq!(outcome.finished.len(), 2, "{slots} slot(s): {outcome:?}");

    let selected: Vec<(Key, Key)> = plan
      .runs
      .iter()
      .map(|run| Ok((run.key, selected(&store, &run.key)?)))
      .collect::<Result<_, Box<dyn Error>>>()?;
    digests.push(selected);
  }

  assert_eq!(digests[0], digests[1], "the same runs, the same selected weights");

  Ok(())
}

#[test]
fn a_worker_asked_to_work_through_a_tier_on_a_store_without_one_is_refused_before_any_work() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::cap_readers(&store, "demo")?;

  let catalog = Catalog::read(&demo_catalogue())?;
  let plan = plan(
    &store,
    &catalog,
    "demo",
    "demo",
    &demo_plan_options(&store, &catalog, 1, &[1], false, false)?,
    &HashedText,
    &Cancel::new(),
  )?;
  let refused = work(
    &store,
    &plan,
    &test_compute()?,
    &through("lonely", 0),
    &HashedText,
    &Cancel::new(),
  );

  assert!(
    matches!(refused, Err(TrainError::Matrix(MatrixError::NoTier))),
    "{refused:?}"
  );
  assert!(!store.contains(&plan.runs[0].key), "nothing was trained");

  Ok(())
}

#[test]
fn an_upload_failure_fails_no_run_and_its_record_reaches_the_tier_or_is_listed_unpushed() -> TestResult {
  // A few failures: the worker's pushes after the run put the record on the tier. Every upload failing: the record
  // stays here, and the run is listed as unpushed.
  for (failing, reaches) in [(3, true), (1_000, false)] {
    let root = testing::tempdir()?;
    let (watched, seen) = Watched::open(&tier_dir(root.path())?)?;
    let (store, plan) = planner(&root.path().join("planner"), watched.clone(), 1, &[1], &HashedText)?;
    let run = plan.runs[0].key;

    seen.failing.store(failing, Ordering::SeqCst);

    let outcome = work(
      &store,
      &plan,
      &test_compute()?,
      &through("uploader", 0),
      &HashedText,
      &Cancel::new(),
    )?;

    assert_eq!(outcome.finished, [run], "{failing} failing: {outcome:?}");
    assert!(
      seen.uploads().iter().any(|(_, through)| !through),
      "{failing} failing: uploads failed"
    );
    assert!(store.without_tier().contains(&run), "the record is in this store");
    assert_eq!(
      store.tier_manifest(&run)?.is_some(),
      reaches,
      "{failing} failing: whether the record is on the tier"
    );

    if reaches {
      assert!(outcome.unpushed.is_empty(), "{outcome:?}");
    } else {
      assert_eq!(outcome.unpushed, [run], "the run is listed as unpushed");
    }
  }

  Ok(())
}

#[test]
fn a_store_holding_other_text_target_bytes_under_the_plans_key_refuses_the_run_and_trains_nothing() -> TestResult {
  let root = testing::tempdir()?;
  let tier = DirTier::open(tier_dir(root.path())?)?;
  let (planner, published) = planner(
    &root.path().join("planner"),
    tier.clone(),
    1,
    &[1],
    &Inexact { flip: false },
  )?;

  // The other store builds its own copy of the targets before it ever sees the tier.
  let other = Store::open(root.path().join("other"))?;
  let local = other.clone();
  testing::cap_readers(&other, "demo")?;
  let catalog = Catalog::read(&demo_catalogue())?;
  let its_own = plan(
    &other,
    &catalog,
    "demo",
    "demo",
    &demo_plan_options(&other, &catalog, 1, &[1], false, false)?,
    &Inexact { flip: true },
    &Cancel::new(),
  )?;

  assert_eq!(
    its_own.runs.iter().map(|run| run.key).collect::<Vec<_>>(),
    published.runs.iter().map(|run| run.key).collect::<Vec<_>>(),
    "both planners compute the same run keys"
  );

  let other = Store::open(root.path().join("other"))?.with_remote(tier.clone());
  let read = Plan::read(&other, &published.key)?;
  let run = published.runs[0].key;
  let refused = work(
    &other,
    &read,
    &test_compute()?,
    &through("other", 0),
    &Inexact { flip: true },
    &Cancel::new(),
  )?;

  // The targets' line is the one whose recorded content differs between the two bills.
  let bill = |store: &Store, key: &Key| -> Result<Bill, Box<dyn Error>> {
    let artifact = store.without_tier().get(key)?.ok_or("the bill")?;

    Ok(read_json(&artifact, BILL)?)
  };
  let (theirs, mine) = bill(&planner, &published.runs[0].bill)?
    .lines
    .iter()
    .zip(&bill(&local, &its_own.runs[0].bill)?.lines)
    .find(|(theirs, mine)| theirs.content != mine.content)
    .map(|(theirs, mine)| (theirs.content, mine.content))
    .ok_or("the two bills differ at the text targets")?;
  let why = &refused.refused.first().ok_or("a refusal")?.1;

  assert!(refused.finished.is_empty(), "{refused:?}");
  assert_eq!(refused.refused.len(), 1, "the run is refused: {refused:?}");
  assert!(
    why.contains(&mine.to_string()) && why.contains(&theirs.to_string()),
    "both hashes are named: {why}"
  );
  assert!(!other.without_tier().contains(&run), "nothing was trained");

  let finished = work(
    &planner,
    &published,
    &test_compute()?,
    &through("planner", 0),
    &Inexact { flip: false },
    &Cancel::new(),
  )?;

  assert_eq!(finished.finished, [run], "the planner's store trains it, once");

  Ok(())
}
