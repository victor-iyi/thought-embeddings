//! Determinism against the remote tier, producer errors, reads, pins, listings, status and garbage collection.

use std::fs;
use std::path::Path;
use std::time::Duration;

use serde_json::json;
use the_store::{
  BoxError, Determinism, DirTier, GcOptions, Key, Outcome, Producer, Recipe, Store, StoreError, Verification,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn recipe(kind: &str) -> Result<Recipe, StoreError> {
  Recipe::new(kind, Producer::with_closure("test/maintenance", "1", "closure")).params(&json!({}))
}

fn writes(text: &'static str) -> impl FnOnce(&Path) -> Result<(), BoxError> {
  move |dir| {
    fs::write(dir.join("value.txt"), text)?;
    Ok(())
  }
}

/// Collects everything at once: no age spares an artifact or an entry.
const COLLECT_ALL: GcOptions = GcOptions {
  apply: true,
  staging_older_than: Duration::ZERO,
  min_age: Duration::ZERO,
};

/// A remote tier holding `kind`'s artifact made with "first", whose file has since been damaged, so another machine
/// cannot fetch it and must produce it again; returns that machine's store and the directory holding it.
fn damaged_remote_copy(remote: &Path, kind: &str) -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let first = tempfile::tempdir()?;
  let store = Store::open(first.path())?.with_remote(DirTier::open(remote)?);
  let (artifact, _) = store.get_or_create(&recipe(kind)?, Determinism::Exact, writes("first"))?;
  let key = artifact.key();

  let held = remote
    .join("objects")
    .join(key.shard())
    .join(key.to_hex())
    .join("value.txt");

  fs::write(held, "fir5t")?;

  let second = tempfile::tempdir()?;
  let store = Store::open(second.path())?.with_remote(DirTier::open(remote)?);

  Ok((second, store))
}

#[test]
fn an_exact_producer_that_disagrees_with_the_remote_record_publishes_nothing() -> TestResult {
  let remote = tempfile::tempdir()?;
  let (_second, store) = damaged_remote_copy(remote.path(), "exact")?;
  let key = recipe("exact")?.key();
  let result = store.get_or_create(&recipe("exact")?, Determinism::Exact, writes("second"));

  assert!(
    matches!(&result, Err(StoreError::Nondeterministic { key: k, local, remote }) if *k == key && local != remote),
    "{result:?}"
  );

  assert!(!store.contains(&key), "the disagreement is never served as a later hit");
  assert_eq!(fs::read_dir(store.root().join("tmp"))?.count(), 0);

  // The same bytes as the remote's record agree with it, so they publish.
  let (_, outcome) = store.get_or_create(&recipe("exact")?, Determinism::Exact, writes("first"))?;
  assert_eq!(outcome, Outcome::Created);

  Ok(())
}

#[test]
fn a_recipe_deterministic_producer_may_differ_from_the_remote_copy() -> TestResult {
  let remote = tempfile::tempdir()?;
  let (_second, store) = damaged_remote_copy(remote.path(), "trained")?;
  let (artifact, outcome) = store.get_or_create(&recipe("trained")?, Determinism::Recipe, writes("second"))?;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(artifact.manifest.determinism, Determinism::Recipe);
  assert_eq!(fs::read_to_string(artifact.path("value.txt")?)?, "second");

  Ok(())
}

#[test]
fn a_producer_error_keeps_its_cause_and_a_store_error_inside_stays_typed() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let key = recipe("fails")?.key();

  let failed = store.get_or_create(&recipe("fails")?, Determinism::Exact, |_| {
    Err(StoreError::InvalidKey("inner".into()).into())
  });

  let Err(StoreError::Producer {
    key: failed_key,
    source,
  }) = failed
  else {
    panic!("expected a producer error, got {failed:?}");
  };

  assert_eq!(failed_key, key);
  assert!(matches!(source.downcast_ref::<StoreError>(), Some(StoreError::InvalidKey(text)) if text == "inner"));

  assert_eq!(
    StoreError::Producer { key, source }.to_string(),
    format!("producer for {key} failed: not a valid key: \"inner\"")
  );

  Ok(())
}

#[test]
fn get_reads_locally_then_from_the_remote_and_otherwise_finds_nothing() -> TestResult {
  let (remote, first, second) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let key = recipe("shared")?.key();
  let offline = Store::open(first.path())?;

  assert!(offline.get(&key)?.is_none());

  let connected = Store::open(first.path())?.with_remote(DirTier::open(remote.path())?);
  connected.get_or_create(&recipe("shared")?, Determinism::Exact, writes("shared"))?;

  assert_eq!(offline.get(&key)?.map(|artifact| artifact.key()), Some(key));

  let elsewhere = Store::open(second.path())?.with_remote(DirTier::open(remote.path())?);
  assert!(!elsewhere.contains(&key));

  let fetched = elsewhere.get(&key)?.ok_or("the remote holds it")?;
  assert_eq!(fs::read_to_string(fetched.path("value.txt")?)?, "shared");
  assert!(elsewhere.contains(&key), "a fetch installs the copy");
  assert_eq!(elsewhere.verify(&key, false)?, Verification::Stamped, "and stamps it");
  assert!(elsewhere.get(&recipe("never")?.key())?.is_none());

  Ok(())
}

#[test]
fn verifying_an_artifact_the_store_does_not_hold_is_an_io_error() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  assert!(matches!(
    store.verify(&Key::from_bytes([1; 32]), false),
    Err(StoreError::Io { .. })
  ));

  Ok(())
}

#[test]
fn pins_are_named_listed_moved_and_removed() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (one, two) = (Key::from_bytes([1; 32]), Key::from_bytes([2; 32]));

  for bad in ["", "a b", "a/b", "../up", "naïve", "semi;colon"] {
    assert!(
      matches!(store.pin(bad, &one), Err(StoreError::InvalidPinName(name)) if name == bad),
      "{bad:?}"
    );

    assert!(
      matches!(store.unpin(bad), Err(StoreError::InvalidPinName(_))),
      "{bad:?}"
    );
  }

  store.pin("z.last", &one)?;
  store.pin("A-first_1", &two)?;

  assert_eq!(
    store.pins()?,
    [("A-first_1".to_owned(), two), ("z.last".to_owned(), one)]
  );

  store.pin("z.last", &two)?;

  assert_eq!(
    store.pins()?[1],
    ("z.last".to_owned(), two),
    "pinning a name again moves it"
  );

  assert_eq!(
    fs::read_dir(root.path().join("tmp"))?.count(),
    0,
    "no temporary pin left behind"
  );

  store.unpin("z.last")?;
  assert!(matches!(store.unpin("z.last"), Err(StoreError::PinNotFound(name)) if name == "z.last"));
  assert_eq!(store.pins()?.len(), 1);

  Ok(())
}

#[test]
fn keys_lists_published_artifacts_only_sorted_and_skips_strays() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut made = Vec::new();

  for kind in ["k1", "k2", "k3"] {
    made.push(
      store
        .get_or_create(&recipe(kind)?, Determinism::Exact, writes(kind))?
        .0
        .key(),
    );
  }

  made.sort();

  let objects = root.path().join("objects");
  fs::write(objects.join("stray-file"), "")?;
  fs::create_dir_all(objects.join("ab/not-a-key"))?;
  fs::write(objects.join("ab/not-a-key/manifest.json"), "{}")?;
  fs::create_dir_all(objects.join("cd").join(Key::from_bytes([0xcd; 32]).to_hex()))?;

  assert_eq!(
    store.keys()?,
    made,
    "no manifest, no artifact; a non-key name is skipped"
  );

  assert_eq!(store.list()?.len(), 3);

  Ok(())
}

#[test]
fn status_counts_what_the_store_holds() -> TestResult {
  let (root, remote) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?.with_remote(DirTier::open(remote.path())?);
  let (artifact, _) = store.get_or_create(&recipe("counted")?, Determinism::Exact, writes("12345"))?;
  store.pin("counted", &artifact.key())?;
  fs::create_dir(root.path().join("quarantine/old-copy"))?;

  let status = store.status()?;
  assert_eq!(status.root, root.path());
  assert_eq!((status.artifacts, status.unreadable, status.bytes), (1, 0, 5));
  assert_eq!((status.pins, status.quarantined, status.stale_staging), (1, 1, 0));
  assert_eq!(status.remote, Some(format!("dir:{}", remote.path().display())));
  assert!(format!("{store:?}").contains("dir:"), "Debug names the remote tier");

  Ok(())
}

#[test]
fn a_store_without_a_remote_pushes_nothing() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  store.get_or_create(&recipe("local")?, Determinism::Exact, writes("x"))?;

  assert_eq!(store.push()?, 0);
  assert_eq!(store.status()?.remote, None);

  Ok(())
}

#[test]
fn gc_spares_an_artifact_whose_key_is_locked_until_the_lock_is_released() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (orphan, _) = store.get_or_create(&recipe("orphan")?, Determinism::Exact, writes("x"))?;
  // The lock a producer or fetcher of this key would hold.
  let lock = fs::File::open(root.path().join("locks").join(format!("{}.lock", orphan.key())))?;
  lock.lock()?;

  let report = store.gc(COLLECT_ALL)?;
  assert_eq!((report.spared, report.unreachable.len()), (1, 0));
  assert!(store.contains(&orphan.key()));

  drop(lock);

  let report = store.gc(COLLECT_ALL)?;
  assert_eq!(report.unreachable, [orphan.key()]);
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

  let dry = store.gc(GcOptions {
    apply: false,
    ..COLLECT_ALL
  })?;

  assert_eq!((dry.stale_staging, dry.old_quarantine, dry.applied), (1, 2, false));
  assert!(stale.exists());

  let applied = store.gc(COLLECT_ALL)?;

  assert_eq!(
    (applied.stale_staging, applied.old_quarantine, applied.applied),
    (1, 2, true)
  );

  assert_eq!(fs::read_dir(root.path().join("tmp"))?.count(), 0);
  assert_eq!(fs::read_dir(root.path().join("quarantine"))?.count(), 0);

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
fn an_artifact_path_is_not_checked_against_the_manifest() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (artifact, _) = store.get_or_create(&recipe("paths")?, Determinism::Exact, writes("x"))?;
  let missing = artifact.path("not-in-the-artifact.txt")?;

  assert!(missing.starts_with(&artifact.dir) && !missing.exists());

  assert!(
    matches!(artifact.npy("value.txt"), Err(StoreError::Npy { .. })),
    "a text file is not an NPY array"
  );

  Ok(())
}

#[test]
fn a_manifest_is_read_from_the_remote_tier_without_fetching_the_artifact() -> TestResult {
  let remote = tempfile::tempdir()?;
  let first = tempfile::tempdir()?;
  let store = Store::open(first.path())?.with_remote(DirTier::open(remote.path())?);
  let (artifact, _) = store.get_or_create(&recipe("manifest")?, Determinism::Exact, writes("held"))?;
  store.push()?;

  let second = tempfile::tempdir()?;
  let elsewhere = Store::open(second.path())?.with_remote(DirTier::open(remote.path())?);
  let manifest = elsewhere.manifest(&artifact.key())?.ok_or("on the remote tier")?;

  assert_eq!(manifest.files, artifact.manifest.files);
  assert!(!elsewhere.contains(&artifact.key()), "nothing was fetched");

  assert!(
    Store::open(tempfile::tempdir()?.path())?
      .manifest(&artifact.key())?
      .is_none()
  );

  Ok(())
}

#[test]
fn a_key_built_while_a_pool_asks_for_it_from_every_worker_never_waits_on_itself() -> TestResult {
  use rayon::prelude::*;

  // The holder of a key's lock hashes and syncs its files in parallel; were it a worker of this pool, it could take
  // another item asking for the same key while it waits, and wait on itself. The timeout turns a hang into a failure.
  let (sender, receiver) = std::sync::mpsc::channel();

  std::thread::spawn(move || {
    let run = || -> Result<(), String> {
      let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .map_err(|e| e.to_string())?;

      for _ in 0..40 {
        let root = tempfile::tempdir().map_err(|e| e.to_string())?;
        let store = Store::open(root.path()).map_err(|e| e.to_string())?;
        let recipe = recipe("crowded").map_err(|e| e.to_string())?;

        let built: usize = pool.install(|| {
          (0..128)
            .into_par_iter()
            .map(|i| {
              if i % 8 != 0 {
                let started = std::time::Instant::now();

                while started.elapsed() < Duration::from_micros(200) {
                  std::hint::spin_loop();
                }

                return 0;
              }

              store
                .get_or_create(&recipe, Determinism::Exact, |dir| {
                  for f in 0..32_u8 {
                    fs::write(dir.join(format!("f{f}.bin")), vec![f; 1 << 16])?;
                  }

                  Ok(())
                })
                .map_or(0, |_| 1)
            })
            .sum()
        });

        if built != 16 {
          return Err(format!("{built} of 16 callers got the artifact"));
        }
      }

      Ok(())
    };

    let _ = sender.send(run());
  });

  let outcome = receiver
    .recv_timeout(Duration::from_secs(120))
    .map_err(|_| "hung: a key's lock held by a thread that took a job asking for it")?;

  Ok(outcome?)
}
