//! A second store that never built the dataset takes a plan by its key and finishes it, and a worker killed after it pushed a segment has its run finished by another store.

use the_compute::NUMERICS_EPOCH;
use the_runs::segment::chain::{self, Sides};
use the_store::{Cancel, DirTier, Store, Tier};
use the_train::catalog::Catalog;
use the_train::matrix::work;
use the_train::testing::{HashedText, demo_catalogue, demo_plan_options, test_compute};
use the_train::{Plan, plan};
use the_view::{View, testing};

use super::support::{
  Settings, TestResult, assert_dead_attempt_lost, child, planner, sealed, selected, through, tier_dir, wait_for,
};

#[test]
fn a_second_store_that_never_built_the_dataset_takes_the_plan_by_its_key_and_finishes_its_runs() -> TestResult {
  let root = testing::tempdir()?;
  let tier = DirTier::open(tier_dir(root.path())?)?;
  let catalog = Catalog::read(&demo_catalogue())?;
  let cancel = Cancel::new();

  // The planner builds and plans locally, then publishes the plan and its bills to the tier, no input.
  let local = Store::open(root.path().join("planner"))?;
  testing::cap_readers(&local, "demo")?;
  plan(
    &local,
    &catalog,
    "demo",
    "demo",
    &demo_plan_options(&local, &catalog, 1, &[1], false, false)?,
    &HashedText,
    &cancel,
  )?;

  let planner = Store::open(root.path().join("planner"))?.with_remote(tier.clone());
  let bare = plan(
    &planner,
    &catalog,
    "demo",
    "demo",
    &demo_plan_options(&local, &catalog, 1, &[1], true, false)?,
    &HashedText,
    &cancel,
  )?;
  assert!(
    !bare.missing.is_empty(),
    "the tier lacks the inputs, and the planner lists them"
  );

  let second = Store::open(root.path().join("second"))?.with_remote(tier.clone());
  let read = Plan::read(&second, &bare.key)?;
  let run = read.runs[0].key;
  assert_eq!(read.runs.iter().map(|run| run.key).collect::<Vec<_>>(), [run]);

  let stopped = work(
    &second,
    &read,
    &test_compute()?,
    &through("second", 0),
    &HashedText,
    &cancel,
  );
  let error = stopped
    .err()
    .ok_or("a worker with no inputs on either side stops")?
    .to_string();

  assert!(
    error.contains("the train plan --remote --push-inputs"),
    "the way out is named: {error}"
  );
  assert!(!second.contains(&run), "nothing was trained");
  assert!(
    chain::read(&second, &run, NUMERICS_EPOCH, Sides::LocalAndTier)?
      .links
      .is_empty(),
    "no segment was sealed"
  );

  // With the inputs pushed the same worker finishes the run, still with no dataset of its own.
  let pushed = plan(
    &planner,
    &catalog,
    "demo",
    "demo",
    &demo_plan_options(&local, &catalog, 1, &[1], true, true)?,
    &HashedText,
    &cancel,
  )?;
  assert_eq!(pushed.key, bare.key, "one plan");

  let outcome = work(
    &second,
    &read,
    &test_compute()?,
    &through("second", 0),
    &HashedText,
    &cancel,
  )?;

  assert_eq!(outcome.finished, [run]);
  assert!(
    second.without_tier().contains(&run),
    "the record is in the second store"
  );
  assert!(
    View::open(&second.without_tier(), "demo").is_err(),
    "the second store never built the dataset"
  );

  Ok(())
}

#[test]
fn a_worker_killed_after_it_pushed_a_segment_has_its_run_finished_by_a_second_store() -> TestResult {
  for tier_every in [4, 0] {
    let root = testing::tempdir()?;
    let dir = tier_dir(root.path())?;
    let tier = DirTier::open(&dir)?;
    let (planner, plan) = planner(&root.path().join("planner"), tier.clone(), 1, &[1], &HashedText)?;
    let run = plan.runs[0].clone();

    // The run straight through, on the planner's own store with no tier.
    let local = planner.without_tier();
    let straight = the_train::run(
      &local,
      &run.spec,
      &test_compute()?,
      &the_train::Exec::default(),
      &HashedText,
      None,
      &Cancel::new(),
    )?;
    assert!(matches!(straight, the_train::Outcome::Finished(_)), "{straight:?}");

    let settings = Settings {
      store: root.path().join("first"),
      tier: dir.clone(),
      claims: true,
      plan: plan.key,
      owner: "first".to_owned(),
      tier_every,
      every: 1,
      pause_ms: 150,
      lifetime_ms: 1_000,
      release: None,
    };
    let (mut first, seals) = child(&settings)?;
    let probe = Store::open(root.path().join("probe"))?.with_remote(tier.clone());

    // The second segment is sealed, and with `tier_every` a state is on the tier, before the kill.
    sealed(&seals, 1)?;

    if tier_every > 0 {
      wait_for("a state on the tier", || {
        let found = chain::read(&probe, &run.key, NUMERICS_EPOCH, Sides::LocalAndTier)?;

        Ok(chain::restorable(&probe, &found)?.is_some())
      })?;
    }

    first.kill()?;
    first.wait()?;

    let pushed = chain::read(&probe, &run.key, NUMERICS_EPOCH, Sides::LocalAndTier)?;
    let head = pushed
      .head()
      .map(|link| link.ordinal)
      .ok_or("the dead worker pushed a segment")?;
    let newest = chain::restorable(&probe, &pushed)?.map(|found| (found.segment, found.state.manifest.key));

    // Its claim lapses a second after its last renewal.
    wait_for("the dead worker's claim to lapse", || {
      let now = the_store::now_unix_ms();

      Ok(tier.claims()?.iter().all(|(_, claim)| claim.expires_unix_ms <= now))
    })?;

    let second = Store::open(root.path().join("second"))?.with_remote(tier.clone());
    let read = Plan::read(&second, &plan.key)?;
    let outcome = work(
      &second,
      &read,
      &test_compute()?,
      &through("second", tier_every),
      &HashedText,
      &Cancel::new(),
    )?;

    assert_eq!(outcome.finished, [run.key], "tier_every {tier_every}: {outcome:?}");
    assert!(outcome.superseded.is_empty(), "no push answered `Differs`");

    let found = chain::read(&second, &run.key, NUMERICS_EPOCH, Sides::LocalAndTier)?;
    let joined = found
      .links
      .iter()
      .find(|link| link.attempt().is_some_and(|attempt| attempt.number > 1))
      .ok_or("the second store sealed a segment")?;
    let restored = joined.attempt().and_then(|attempt| attempt.restored);

    assert_eq!(
      joined.ordinal,
      head + 1,
      "tier_every {tier_every}: it seals after the dead worker's head"
    );
    assert!(found.forks.is_empty(), "tier_every {tier_every}: no fork");
    assert!(
      the_runs::verify(&second, &run.key.to_hex())?.is_clean(),
      "tier_every {tier_every}: verify finds nothing broken"
    );

    if tier_every > 0 {
      assert!(newest.is_some(), "the dead worker pushed a state");
      assert_eq!(
        restored.map(|parent| (parent.segment, parent.state)),
        newest,
        "the second store restored the newest state on the tier"
      );
    } else {
      assert!(
        restored.is_none(),
        "with no state on the tier it starts from the beginning"
      );
      assert_dead_attempt_lost(&second, &run.key)?;
    }

    assert_eq!(
      selected(&second, &run.key)?,
      selected(&local, &run.key)?,
      "tier_every {tier_every}: the same model as the uninterrupted run"
    );
  }

  Ok(())
}
