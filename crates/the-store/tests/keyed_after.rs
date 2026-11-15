//! Producers that learn their recipe only by producing: published once, safe from sweeps while they run, and free
//! to run side by side.

mod common;

use std::fs;
use std::sync::mpsc;

use common::{COLLECT_ALL, TestResult, recipe, tmp_entries};
use serde_json::json;
use the_store::{BoxError, Determinism, FileEntry, Key, Outcome, Recipe, Store, StoreError};

#[test]
fn an_artifact_keyed_after_it_is_produced_is_published_once() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let produce = |content: &'static str| {
    move |dir: &std::path::Path| -> Result<(Recipe, Vec<FileEntry>), BoxError> {
      fs::write(dir.join("value.txt"), content)?;
      Ok((recipe("late", &json!({ "content": content }))?, Vec::new()))
    }
  };

  let (first, outcome) = store.create_keyed_after("late a", Determinism::Exact, produce("a"))?;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(first.key(), recipe("late", &json!({ "content": "a" }))?.key());
  assert_eq!(fs::read_to_string(first.path("value.txt")?)?, "a");

  // The same recipe again: the published copy wins and the new one is dropped, staging included.
  let (again, outcome) = store.create_keyed_after("late a", Determinism::Exact, produce("a"))?;

  assert_eq!((again.key(), outcome), (first.key(), Outcome::Raced));
  assert_eq!(tmp_entries(&store)?, 0);

  // A failing producer publishes nothing and leaves no staging.
  let failed = store.create_keyed_after("late b", Determinism::Exact, |_| Err("no".into()));

  assert!(matches!(failed, Err(StoreError::Producer { .. })));
  assert_eq!(tmp_entries(&store)?, 0);
  assert_eq!(store.status()?.artifacts, 1);

  Ok(())
}

#[test]
fn a_sweep_or_gc_while_a_keyed_after_producer_runs_leaves_its_staging_alone() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  // A clone stands in for a second build (or Python's `Store.sweep_staging`) sweeping the same root.
  let sweeper = store.clone();

  let (artifact, outcome) = store.create_keyed_after("swept while producing", Determinism::Exact, |dir| {
    fs::write(dir.join("a.txt"), "first")?;

    assert_eq!(sweeper.sweep_staging()?, 0, "a live producer's staging was swept");

    let report = sweeper.gc(COLLECT_ALL)?;

    assert_eq!(
      report.stale_staging, 0,
      "a live producer's staging was counted as stale"
    );

    assert!(dir.is_dir());

    fs::write(dir.join("b.txt"), "second")?;

    Ok((recipe("keyed.swept", &json!({}))?, Vec::new()))
  })?;

  assert_eq!(outcome, Outcome::Created);

  let files: Vec<&str> = artifact.manifest.files.iter().map(|file| file.path.as_str()).collect();

  assert_eq!(files, ["a.txt", "b.txt"]);

  assert_eq!(
    tmp_entries(&store)?,
    0,
    "the provisional staging is gone once installed"
  );

  // With no producer left, the provisional key is free again and its leftovers are swept.
  fs::create_dir(
    store
      .root()
      .join("tmp")
      .join(format!("{}-left", Key::from(blake3::hash(b"swept while producing")))),
  )?;

  assert_eq!(store.sweep_staging()?, 1);

  Ok(())
}

#[test]
fn keyed_after_producers_with_the_same_hint_run_side_by_side() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (to_b, from_a) = mpsc::channel::<()>();
  let (to_a, from_b) = mpsc::channel::<()>();

  // Each producer announces itself and waits for the other: if one blocked the other (an exclusive provisional
  // lock), the wait would time out instead.
  let run = |send: mpsc::Sender<()>, receive: mpsc::Receiver<()>| {
    let store = store.clone();

    move || {
      store.create_keyed_after("same hint", Determinism::Exact, move |dir| {
        send.send(())?;
        receive.recv_timeout(std::time::Duration::from_secs(10))?;
        fs::write(dir.join("v.txt"), "same")?;

        Ok((recipe("keyed.parallel", &json!({}))?, Vec::new()))
      })
    }
  };

  let (a, b) = std::thread::scope(|scope| {
    let a = scope.spawn(run(to_b, from_b));
    let b = scope.spawn(run(to_a, from_a));

    (a.join(), b.join())
  });

  let (a, b) = (
    a.map_err(|_| "producer a panicked")??,
    b.map_err(|_| "producer b panicked")??,
  );

  let mut outcomes = [a.1, b.1];
  outcomes.sort_by_key(|outcome| *outcome != Outcome::Created);

  assert_eq!(outcomes, [Outcome::Created, Outcome::Raced]);
  assert_eq!(a.0.key(), b.0.key());
  assert_eq!(tmp_entries(&store)?, 0);

  Ok(())
}
