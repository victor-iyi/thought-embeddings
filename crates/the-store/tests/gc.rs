//! Garbage collection in parallel: the report lists what went oldest first on any number of threads, leftovers that
//! share a key all go in one pass, and a cancelled collection removes nothing.

mod common;

use std::fs;
use std::path::Path;

use common::{
  COLLECT_ALL, REPORT_ALL, TestResult, entries, lock_path, named, on_threads, published_at, recipe, writes,
};
use serde_json::json;
use the_store::{Cancel, Determinism, Key, Store, StoreError};

/// What every orphan made by [`with_orphans`] holds: one file of these bytes.
const ORPHAN: &str = "orphan";

/// A store at `root` holding a pinned artifact, the input it was made from, and `orphans` artifacts no pin reaches;
/// returns the store and the orphans' keys in the order a collection reports them (oldest first, then by key).
fn with_orphans(root: &Path, orphans: u32) -> Result<(Store, Vec<Key>), Box<dyn std::error::Error>> {
  let store = Store::open(root)?;
  let (input, _) = store.get_or_create(&named("input")?, Determinism::Exact, writes("in"))?;
  let (pinned, _) = store.get_or_create(&named("pinned")?.input(input.key()), Determinism::Exact, writes("out"))?;
  store.pin("kept", &pinned.key())?;

  let mut order = Vec::new();

  for n in 0..orphans {
    let made = recipe("orphan", &json!({ "n": n }))?;
    let (orphan, _) = store.get_or_create(&made, Determinism::Exact, writes(ORPHAN))?;

    // Three publication times shared by many artifacts, so the order within one time is put to the test too.
    let created = 1_000 + u64::from(n % 3);
    published_at(&orphan, created)?;
    order.push((created, orphan.key()));
  }

  order.sort_unstable();

  Ok((store, order.into_iter().map(|(_, key)| key).collect()))
}

#[test]
fn the_report_lists_what_went_oldest_first_on_any_number_of_threads() -> TestResult {
  let (one, many) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (single, expected) = with_orphans(one.path(), 30)?;
  let (pooled, same) = with_orphans(many.path(), 30)?;

  assert_eq!(expected, same, "the same recipes give the same keys in both stores");

  assert_eq!(on_threads(1, || single.gc(REPORT_ALL))??.unreachable, expected);
  assert_eq!(on_threads(8, || pooled.gc(REPORT_ALL))??.unreachable, expected);
  assert_eq!(single.keys()?.len(), 32, "a report removes nothing");

  let on_one = on_threads(1, || single.gc(COLLECT_ALL))??;
  let on_eight = on_threads(8, || pooled.gc(COLLECT_ALL))??;

  for (report, store) in [(&on_one, &single), (&on_eight, &pooled)] {
    assert_eq!(report.unreachable, expected);

    assert_eq!(
      (report.kept, report.spared, report.unreachable_bytes),
      (2, 0, 30 * ORPHAN.len() as u64)
    );

    assert_eq!(store.keys()?.len(), 2, "only the pinned artifact and its input stay");

    assert_eq!(
      entries(store, "stamps")?,
      2,
      "a collected artifact's stamp goes with it"
    );
  }

  Ok(())
}

#[test]
fn leftovers_that_share_a_key_all_go_in_one_pass() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let (twice, once) = (
    Key::from(blake3::hash(b"left twice")),
    Key::from(blake3::hash(b"left once")),
  );

  // What sixteen interrupted attempts at one key leave behind, and one attempt at another.
  let leave = |sub: &str| -> Result<(), std::io::Error> {
    for attempt in 0..16 {
      fs::create_dir(store.root().join(sub).join(format!("{twice}-1-2-{attempt}")))?;
    }

    fs::create_dir(store.root().join(sub).join(format!("{once}-1-2-3")))
  };

  leave("tmp")?;
  leave("quarantine")?;

  // Entries named after one key are judged under one hold of that key's lock: none of them is taken for a live
  // producer's because a sibling was being looked at.
  let report = on_threads(8, || store.gc(REPORT_ALL))??;
  assert_eq!((report.stale_staging, report.old_quarantine), (17, 17));

  let applied = on_threads(8, || store.gc(COLLECT_ALL))??;
  assert_eq!((applied.stale_staging, applied.old_quarantine), (17, 17));
  assert_eq!((entries(&store, "tmp")?, entries(&store, "quarantine")?), (0, 0));

  leave("tmp")?;
  assert_eq!(on_threads(8, || store.sweep_staging())??, 17);

  // While a producer holds the key, all of its entries are spared together.
  leave("tmp")?;

  let lock = fs::File::create(lock_path(store.root(), &twice))?;
  lock.lock()?;

  assert_eq!(store.gc(COLLECT_ALL)?.stale_staging, 1);
  assert_eq!(entries(&store, "tmp")?, 16);

  drop(lock);

  assert_eq!(store.sweep_staging()?, 16);

  Ok(())
}

#[test]
fn a_cancelled_collection_removes_nothing_and_a_rerun_finishes_it() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, expected) = with_orphans(root.path(), 6)?;

  let stale = store
    .root()
    .join("tmp")
    .join(format!("{}-1-2-3", Key::from(blake3::hash(b"stale"))));

  fs::create_dir(&stale)?;

  let cancel = Cancel::new();
  cancel.cancel();

  assert!(matches!(
    store.gc_cancellable(COLLECT_ALL, &cancel),
    Err(StoreError::Cancelled)
  ));

  assert_eq!(store.keys()?.len(), 8);
  assert!(stale.is_dir());

  let report = store.gc_cancellable(COLLECT_ALL, &Cancel::new())?;

  assert_eq!(report.unreachable, expected);
  assert_eq!((report.kept, report.stale_staging), (2, 1));
  assert!(!stale.exists());

  Ok(())
}
