//! Garbage collection: what pins reach stays, young artifacts, locked keys and live staging are spared, old leftovers
//! go, an unreadable pin or manifest stops it, and in parallel the report lists what went oldest first on any number
//! of threads, leftovers that share a key go in one pass, and a cancelled collection removes nothing. Pins and a
//! collection that removes wait for each other, and a collection unpublishes an artifact, and takes its lock file,
//! as it removes it.

mod common;

use std::fs;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use common::{
  COLLECT_ALL, REPORT_ALL, TestResult, entries, lock_path, named, on_threads, published_at, recipe, tmp_entries, write,
  writes,
};
use serde_json::json;
use the_store::{BoxError, Cancel, Determinism, GcOptions, Key, Store, StoreError};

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

#[test]
fn gc_keeps_what_pins_reach_and_removes_the_rest() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  // An input, an artifact derived from it and pinned, and an artifact nothing names.
  let (input, _) = store.get_or_create(&recipe("input", &json!({}))?, Determinism::Exact, write("in"))?;
  let derived = recipe("derived", &json!({}))?.input(input.key());
  let (derived, _) = store.get_or_create(&derived, Determinism::Exact, write("out"))?;
  let (orphan, _) = store.get_or_create(&recipe("orphan", &json!({}))?, Determinism::Exact, write("x"))?;

  store.pin("berger-zab", &derived.key())?;
  fs::create_dir_all(root.path().join("tmp/abandoned"))?;

  let dry = store.gc(REPORT_ALL)?;

  assert_eq!(dry.kept, 2);
  assert_eq!(dry.unreachable, vec![orphan.key()]);
  assert!(store.contains(&orphan.key()));

  store.gc(COLLECT_ALL)?;

  assert!(!store.contains(&orphan.key()));
  assert!(store.contains(&input.key()) && store.contains(&derived.key()));
  assert_eq!(store.status()?.stale_staging, 0);

  assert!(matches!(
    store.pin("bad name", &derived.key()),
    Err(StoreError::InvalidPinName(_))
  ));

  Ok(())
}

#[test]
fn gc_spares_young_artifacts_and_live_staging() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  // Staging of any age goes; an artifact goes only once it is an hour old.
  let spare_young = GcOptions {
    min_age: Duration::from_hours(1),
    ..COLLECT_ALL
  };

  let (young, _) = store.get_or_create(&recipe("young", &json!({}))?, Determinism::Exact, |dir| {
    fs::write(dir.join("a.txt"), "y")?;

    // A producer holds its key's lock: its staging is neither counted as stale nor removed.
    let report = store.gc(spare_young)?;

    assert_eq!(report.stale_staging, 0);
    assert!(dir.join("a.txt").is_file());

    Ok(())
  })?;

  let report = store.gc(spare_young)?;

  assert_eq!(report.spared, 1);
  assert!(store.contains(&young.key()));

  // The same kind of entry with no producer behind it is stale, and goes.
  let abandoned = store.root().join("tmp").join(format!("{}-abandoned", young.key()));
  fs::create_dir(&abandoned)?;

  assert_eq!(store.gc(spare_young)?.stale_staging, 1);
  assert!(!abandoned.exists());

  Ok(())
}

#[test]
fn gc_spares_an_artifact_whose_key_is_locked_until_the_lock_is_released() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (orphan, _) = store.get_or_create(&named("orphan")?, Determinism::Exact, writes("x"))?;

  // The lock a producer or fetcher of this key would hold.
  let lock = fs::File::open(lock_path(root.path(), &orphan.key()))?;
  lock.lock()?;

  let report = store.gc(COLLECT_ALL)?;

  assert_eq!((report.spared, report.unreachable.len()), (1, 0));

  assert_eq!(
    report.unreachable_bytes, 0,
    "the bytes of an artifact that stayed are not counted as removed"
  );

  assert!(store.contains(&orphan.key()));

  drop(lock);

  let report = store.gc(COLLECT_ALL)?;

  assert_eq!(report.unreachable, [orphan.key()]);
  assert_eq!((report.spared, report.unreachable_bytes), (0, 1));
  assert!(!store.contains(&orphan.key()));

  assert!(
    !root
      .path()
      .join("stamps")
      .join(format!("{}.json", orphan.key()))
      .exists(),
    "its stamp goes too"
  );

  Ok(())
}

#[test]
fn gc_removes_old_quarantine_and_staging_and_reports_them_first() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let stale = root
    .path()
    .join("tmp")
    .join(format!("{}-1-2-3", Key::from_bytes([4; 32])));

  fs::create_dir(&stale)?;
  fs::write(root.path().join("quarantine").join("stray-file"), "x")?;

  fs::create_dir(
    root
      .path()
      .join("quarantine")
      .join(format!("{}-1-2-3", Key::from_bytes([5; 32]))),
  )?;

  let dry = store.gc(REPORT_ALL)?;

  assert_eq!((dry.stale_staging, dry.old_quarantine, dry.applied), (1, 2, false));
  assert!(stale.exists());

  let applied = store.gc(COLLECT_ALL)?;

  assert_eq!(
    (applied.stale_staging, applied.old_quarantine, applied.applied),
    (1, 2, true)
  );

  assert_eq!((tmp_entries(&store)?, entries(&store, "quarantine")?), (0, 0));

  // With the default ages, fresh entries are neither reported nor removed.
  fs::create_dir(&stale)?;

  let default = store.gc(GcOptions {
    apply: true,
    ..GcOptions::default()
  })?;

  assert_eq!(default.stale_staging, 0);
  assert!(stale.exists());

  Ok(())
}

#[test]
fn a_pin_that_holds_no_key_stops_gc_rather_than_freeing_what_it_protected() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("pinned", &json!({}))?;

  store.get_or_create(&r, Determinism::Exact, writes("x"))?;
  store.pin("keep", &r.key())?;

  assert_eq!(
    tmp_entries(&store)?,
    0,
    "a pin is renamed into place, leaving no temporary file"
  );

  assert_eq!(fs::read_to_string(store.root().join("pins/keep"))?, r.key().to_hex());

  fs::write(store.root().join("pins/keep"), b"")?;

  let options = the_store::GcOptions {
    apply: true,
    min_age: std::time::Duration::ZERO,
    ..the_store::GcOptions::default()
  };

  assert!(matches!(store.gc(options), Err(StoreError::GcRefused(_))));

  assert!(
    store.contains(&r.key()),
    "nothing is collected past a pin gc cannot read"
  );

  assert!(store.pins()?.is_empty(), "listing still skips it with a warning");

  Ok(())
}

#[test]
fn a_torn_manifest_is_reported_by_scan_and_stops_gc() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut made = Vec::new();

  for n in 0..2 {
    let (artifact, _) = store.get_or_create(&recipe("torn", &json!({ "n": n }))?, Determinism::Exact, |dir| {
      fs::write(dir.join("a.txt"), format!("{n}"))?;
      Ok::<_, BoxError>(())
    })?;

    made.push(artifact);
  }

  let manifest = made[0].dir.join("manifest.json");
  let text = fs::read(&manifest)?;
  fs::write(&manifest, &text[..50])?;

  let (manifests, unreadable) = store.scan()?;

  assert_eq!(manifests.iter().map(|m| m.key).collect::<Vec<_>>(), [made[1].key()]);
  assert_eq!(unreadable, [made[0].key()]);

  assert_eq!(store.status()?.artifacts, 1);
  assert_eq!(store.status()?.unreadable, 1);
  assert!(matches!(store.list(), Err(StoreError::Corrupt { .. })));

  assert!(matches!(
    store.gc(the_store::GcOptions::default()),
    Err(StoreError::GcRefused(_))
  ));

  // A verification quarantines it; then the store reads whole again.
  assert!(matches!(
    store.verify(&made[0].key(), true),
    Err(StoreError::Corrupt { .. })
  ));

  assert_eq!(store.status()?.unreadable, 0);
  assert_eq!(store.gc(the_store::GcOptions::default())?.spared, 1);

  Ok(())
}

/// Opens the lock file pins and a collection that removes share, as another process would.
fn gc_lock(store: &Store) -> Result<fs::File, std::io::Error> {
  fs::OpenOptions::new()
    .create(true)
    .write(true)
    .truncate(false)
    .open(store.root().join("locks").join("gc.lock"))
}

/// How long a test waits to be sure a call is blocked rather than slow.
const BLOCKED: Duration = Duration::from_millis(300);

#[test]
fn a_pin_and_a_collection_that_removes_wait_for_each_other() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (made, _) = store.get_or_create(&named("pinned.late")?, Determinism::Exact, writes("x"))?;

  // A collection holds the lock: a pin asked for meanwhile is written only once it ends.
  let collecting = gc_lock(&store)?;
  collecting.lock()?;

  std::thread::scope(|scope| -> TestResult {
    let (done, finished) = mpsc::channel();
    let (store, key) = (&store, made.key());

    let pinning = scope.spawn(move || {
      let pinned = store.pin("late", &key);
      let _ = done.send(());
      pinned
    });

    assert!(
      finished.recv_timeout(BLOCKED).is_err(),
      "the pin waits for the collection"
    );

    assert_eq!(store.pins()?, Vec::<(String, Key)>::new());

    collecting.unlock()?;
    pinning.join().map_err(|_| "the pin panicked")??;

    Ok(())
  })?;

  assert_eq!(store.pins()?, [("late".to_owned(), made.key())]);
  store.unpin("late")?;

  // A pin being written holds it shared: a collection that removes waits, and then reads the pin.
  let pinning = gc_lock(&store)?;
  pinning.lock_shared()?;

  let report = std::thread::scope(|scope| -> Result<_, Box<dyn std::error::Error>> {
    let (done, finished) = mpsc::channel();
    let store = &store;

    let collecting = scope.spawn(move || {
      let report = store.gc(COLLECT_ALL);
      let _ = done.send(());
      report
    });

    assert!(
      finished.recv_timeout(BLOCKED).is_err(),
      "the collection waits for the pin"
    );

    assert!(store.contains(&made.key()));

    // Other pins share the lock, so this one goes in while the collection waits.
    store.pin("late", &made.key())?;
    pinning.unlock()?;

    Ok(collecting.join().map_err(|_| "the collection panicked")??)
  })?;

  assert_eq!((report.kept, report.unreachable.len()), (1, 0));
  assert!(store.contains(&made.key()), "the pin written while it waited was read");

  Ok(())
}

#[test]
fn a_collected_artifact_takes_its_lock_file_with_it() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, orphans) = with_orphans(root.path(), 4)?;

  for key in &orphans {
    assert!(lock_path(store.root(), key).is_file(), "producing it locked its key");
  }

  assert_eq!(store.gc(COLLECT_ALL)?.unreachable, orphans);

  for key in &orphans {
    assert_eq!(lock_path(store.root(), key).exists(), !cfg!(unix), "{key}");
  }

  Ok(())
}

#[cfg(unix)]
#[test]
fn a_collection_unpublishes_an_artifact_before_it_removes_its_files() -> TestResult {
  use std::os::unix::fs::PermissionsExt as _;

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let (made, _) = store.get_or_create(&named("sealed")?, Determinism::Exact, |dir| {
    fs::create_dir(dir.join("sealed"))?;
    fs::write(dir.join("sealed/inner.txt"), "kept")?;
    Ok(fs::write(dir.join("value.txt"), "x")?)
  })?;

  // A folder whose files cannot be removed stops the removal part-way, as a crash would.
  let sealed = made.dir.join("sealed");
  fs::set_permissions(&sealed, fs::Permissions::from_mode(0o555))?;

  // A user the permissions do not stop (root) removes everything: there is no part-way to look at.
  if fs::write(sealed.join("probe"), "").is_ok() {
    return Ok(());
  }

  assert!(
    store.gc(COLLECT_ALL).is_err(),
    "a file that cannot be removed fails the collection"
  );

  assert!(
    !store.contains(&made.key()),
    "yet the artifact was unpublished first, whole"
  );

  assert_eq!(store.keys()?, Vec::<Key>::new());

  // What is left is staging named after the key, which a sweep removes once it can.
  let left: Vec<_> = fs::read_dir(store.root().join("tmp"))?.collect::<Result<_, _>>()?;
  assert_eq!(left.len(), 1);

  fs::set_permissions(left[0].path().join("sealed"), fs::Permissions::from_mode(0o755))?;
  assert_eq!(store.sweep_staging()?, 1);

  Ok(())
}
