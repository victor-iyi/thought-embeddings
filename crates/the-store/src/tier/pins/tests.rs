//! Pins shared through a tier: only dataset pins, kept there by a pin, removed there by an unpin, adopted by a fresh
//! store that shares the tier, listed beside a store's own, never a root of a store's garbage collection, and never
//! a condition of a local pin.

use crate::testing::TestResult;
use crate::{Determinism, DirTier, GcOptions, Key, PinsPushed, Producer, Recipe, Store, StoreError, Tier};

/// The key of a recipe named `kind`, for pins that need no artifact.
fn key(kind: &str) -> Key {
  Recipe::new(kind, Producer::built_in("test", "1")).key()
}

/// A store at `local` with the tier at `drive`.
fn tiered(local: &std::path::Path, drive: &std::path::Path) -> Result<Store, crate::StoreError> {
  Ok(Store::open(local)?.with_remote(DirTier::open(drive)?))
}

#[test]
fn a_pin_made_on_one_machine_is_found_by_a_fresh_one_that_shares_the_tier() -> TestResult {
  let (drive, laptop, colab) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let recipe = Recipe::new("test.pin", Producer::built_in("test", "1"));
  let first = tiered(laptop.path(), drive.path())?;
  let (artifact, _) = first.get_or_create(&recipe, Determinism::Exact, |dir| {
    Ok(std::fs::write(dir.join("x"), "x")?)
  })?;

  first.pin("dataset.demo", &artifact.key())?;

  let second = tiered(colab.path(), drive.path())?;

  assert_eq!(
    second.pinned("dataset.demo")?,
    Some(artifact.key()),
    "the tier's pin is adopted"
  );
  assert_eq!(
    Store::open(colab.path())?.pinned("dataset.demo")?,
    Some(artifact.key()),
    "adopted as a local pin, so the next read asks nothing of the tier"
  );

  Ok(())
}

#[test]
fn a_tier_pin_whose_artifact_is_nowhere_is_not_adopted() -> TestResult {
  let (drive, colab) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let tier = DirTier::open(drive.path())?;
  let missing = key("test.pin.missing");

  tier.pin("dataset.ahead", &missing)?;

  let store = Store::open(colab.path())?.with_remote(tier);

  assert_eq!(
    store.pinned("dataset.ahead")?,
    None,
    "an upload still in flight is not a dataset yet"
  );
  assert_eq!(Store::open(colab.path())?.pins()?, [], "and nothing was written here");

  Ok(())
}

#[test]
fn listings_add_the_tiers_pins_and_a_local_pin_wins_its_name() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let tier = DirTier::open(drive.path())?;
  let (mine, theirs) = (key("test.pin.mine"), key("test.pin.theirs"));

  tier.pin("dataset.a", &theirs)?;
  tier.pin("dataset.b", &theirs)?;
  tier.pin("run.x", &theirs)?;
  Store::open(local.path())?.pin("dataset.a", &mine)?;

  let store = Store::open(local.path())?.with_remote(tier);

  assert_eq!(
    store.pins_with_prefix("dataset.")?,
    [("dataset.a".to_owned(), mine), ("dataset.b".to_owned(), theirs)]
  );
  assert_eq!(
    store.pins()?,
    [("dataset.a".to_owned(), mine), ("dataset.b".to_owned(), theirs)],
    "a run's pin on the tier is not shared, so not listed"
  );

  Ok(())
}

#[test]
fn an_unchanged_pin_writes_nothing_on_the_tier_and_a_moved_one_moves_there_too() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = tiered(local.path(), drive.path())?;
  let (a, b) = (key("test.pin.a"), key("test.pin.b"));
  let file = drive.path().join("pins").join("dataset.p");

  store.pin("dataset.p", &a)?;
  let written = std::fs::metadata(&file)?.modified()?;
  store.pin("dataset.p", &a)?;

  assert_eq!(
    std::fs::metadata(&file)?.modified()?,
    written,
    "the same key is not written again"
  );

  store.pin("dataset.p", &b)?;

  assert_eq!(DirTier::open(drive.path())?.pinned("dataset.p")?, Some(b));

  Ok(())
}

#[test]
fn a_rebuild_that_changes_nothing_never_moves_back_a_pin_another_machine_moved() -> TestResult {
  let (drive, laptop) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = tiered(laptop.path(), drive.path())?;
  let (old, new) = (key("test.pin.old"), key("test.pin.new"));

  store.pin("dataset.zuco1", &old)?;
  DirTier::open(drive.path())?.pin("dataset.zuco1", &new)?;
  store.pin("dataset.zuco1", &old)?;

  assert_eq!(DirTier::open(drive.path())?.pinned("dataset.zuco1")?, Some(new));

  Ok(())
}

#[test]
fn an_unpin_removes_the_tiers_pin_so_nothing_brings_the_name_back() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let recipe = Recipe::new("test.pin.unpin", Producer::built_in("test", "1"));
  let store = tiered(local.path(), drive.path())?;
  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    Ok(std::fs::write(dir.join("x"), "x")?)
  })?;

  store.pin("dataset.demo", &artifact.key())?;
  store.unpin("dataset.demo")?;

  assert_eq!(store.pinned("dataset.demo")?, None, "not adopted again");
  assert_eq!(store.pins()?, [], "not listed again");
  assert!(matches!(store.unpin("dataset.demo"), Err(StoreError::PinNotFound(_))));

  Ok(())
}

#[test]
fn a_run_pin_stays_on_its_machine() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = tiered(local.path(), drive.path())?;

  store.pin("run.3f2a.head", &key("test.pin.run"))?;

  assert_eq!(DirTier::open(drive.path())?.pinned("run.3f2a.head")?, None);

  Ok(())
}

#[test]
fn a_tier_pin_that_holds_no_key_reads_as_absent_and_a_push_mends_it() -> TestResult {
  let (drive, laptop, colab) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let recipe = Recipe::new("test.pin.garbage", Producer::built_in("test", "1"));
  let store = tiered(laptop.path(), drive.path())?;
  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    Ok(std::fs::write(dir.join("x"), "x")?)
  })?;

  store.pin("dataset.demo", &artifact.key())?;
  std::fs::write(drive.path().join("pins").join("dataset.demo"), "not a key")?;

  let fresh = tiered(colab.path(), drive.path())?;

  assert_eq!(fresh.pinned("dataset.demo")?, None);
  assert_eq!(fresh.pins()?, []);
  assert_eq!(store.push_pins()?.written, 1);
  assert_eq!(fresh.pinned("dataset.demo")?, Some(artifact.key()));

  Ok(())
}

#[test]
fn a_tier_that_cannot_answer_never_fails_a_local_pin() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = tiered(local.path(), drive.path())?;
  let k = key("test.pin.offline");

  std::fs::remove_dir_all(drive.path())?;

  store.pin("dataset.demo", &k)?;

  assert_eq!(store.pinned("dataset.demo")?, Some(k));
  assert_eq!(store.pins()?, [("dataset.demo".to_owned(), k)]);

  store.unpin("dataset.demo")?;

  Ok(())
}

#[test]
fn a_push_leaves_a_tier_pin_another_machine_moved_and_reports_it() -> TestResult {
  let (drive, laptop) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let recipe = Recipe::new("test.pin.conflict", Producer::built_in("test", "1"));
  let store = Store::open(laptop.path())?;
  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    Ok(std::fs::write(dir.join("x"), "x")?)
  })?;
  let newer = key("test.pin.newer");

  store.pin("dataset.zuco1", &artifact.key())?;
  DirTier::open(drive.path())?.pin("dataset.zuco1", &newer)?;

  let store = store.with_remote(DirTier::open(drive.path())?);
  store.push()?;

  assert_eq!(
    store.push_pins()?,
    PinsPushed {
      written: 0,
      conflicts: vec!["dataset.zuco1".to_owned()]
    }
  );
  assert_eq!(DirTier::open(drive.path())?.pinned("dataset.zuco1")?, Some(newer));

  Ok(())
}

#[test]
fn garbage_collection_keeps_only_what_this_stores_own_pins_reach() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let tier = DirTier::open(drive.path())?;
  let store = Store::open(local.path())?;
  let recipe = Recipe::new("test.pin.gc", Producer::built_in("test", "1"));
  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    Ok(std::fs::write(dir.join("x"), "x")?)
  })?;

  tier.pin("dataset.elsewhere", &artifact.key())?;

  let store = store.with_remote(tier);
  let report = store.gc(GcOptions {
    min_age: std::time::Duration::ZERO,
    ..GcOptions::default()
  })?;

  assert!(
    report.unreachable.iter().any(|key| *key == artifact.key()),
    "a tier's pin protects nothing here: {report:?}"
  );

  Ok(())
}
