//! Determinism against the remote tier, producer errors, reads, pins, listings, status and garbage collection.

mod common;

use std::fs;
use std::path::Path;
use std::time::Duration;

use common::{COLLECT_ALL, REPORT_ALL, TestResult, entries, lock_path, named, object_dir, tmp_entries, writes};
use the_store::{Determinism, DirTier, GcOptions, Key, Outcome, Store, StoreError, Verification};

/// A remote tier holding `kind`'s artifact made with "first", whose file has since been damaged, so another machine
/// cannot fetch it and must produce it again; returns that machine's store and the directory holding it.
fn damaged_remote_copy(remote: &Path, kind: &str) -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let first = tempfile::tempdir()?;
  let store = Store::open(first.path())?.with_remote(DirTier::open(remote)?);
  let (artifact, _) = store.get_or_create(&named(kind)?, Determinism::Exact, writes("first"))?;

  fs::write(object_dir(remote, &artifact.key()).join("value.txt"), "fir5t")?;

  let second = tempfile::tempdir()?;
  let store = Store::open(second.path())?.with_remote(DirTier::open(remote)?);

  Ok((second, store))
}

#[test]
fn an_exact_producer_that_disagrees_with_the_remote_record_publishes_nothing() -> TestResult {
  let remote = tempfile::tempdir()?;
  let (_second, store) = damaged_remote_copy(remote.path(), "exact")?;
  let key = named("exact")?.key();

  let result = store.get_or_create(&named("exact")?, Determinism::Exact, writes("second"));

  assert!(
    matches!(&result, Err(StoreError::Nondeterministic { key: k, local, remote }) if *k == key && local != remote),
    "{result:?}"
  );

  assert!(!store.contains(&key), "the disagreement is never served as a later hit");
  assert_eq!(tmp_entries(&store)?, 0);

  // The same bytes as the remote's record agree with it, so they publish.
  let (_, outcome) = store.get_or_create(&named("exact")?, Determinism::Exact, writes("first"))?;
  assert_eq!(outcome, Outcome::Created);

  Ok(())
}

#[test]
fn a_recipe_deterministic_producer_may_differ_from_the_remote_copy() -> TestResult {
  let remote = tempfile::tempdir()?;
  let (_second, store) = damaged_remote_copy(remote.path(), "trained")?;
  let (artifact, outcome) = store.get_or_create(&named("trained")?, Determinism::Recipe, writes("second"))?;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(artifact.manifest.determinism, Determinism::Recipe);
  assert_eq!(fs::read_to_string(artifact.path("value.txt")?)?, "second");

  Ok(())
}

#[test]
fn a_producer_error_keeps_its_cause_and_a_store_error_inside_stays_typed() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let key = named("fails")?.key();

  let failed = store.get_or_create(&named("fails")?, Determinism::Exact, |_| {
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
  let key = named("shared")?.key();
  let offline = Store::open(first.path())?;

  assert!(offline.get(&key)?.is_none());

  // Made through a store on the same root that has a tier: local for both, and on the tier.
  let connected = Store::open(first.path())?.with_remote(DirTier::open(remote.path())?);
  connected.get_or_create(&named("shared")?, Determinism::Exact, writes("shared"))?;

  assert_eq!(offline.get(&key)?.map(|artifact| artifact.key()), Some(key));

  // Another machine with the same tier: a read fetches, installs and stamps the copy.
  let elsewhere = Store::open(second.path())?.with_remote(DirTier::open(remote.path())?);
  assert!(!elsewhere.contains(&key));

  let fetched = elsewhere.get(&key)?.ok_or("the remote holds it")?;

  assert_eq!(fs::read_to_string(fetched.path("value.txt")?)?, "shared");
  assert!(elsewhere.contains(&key), "a fetch installs the copy");
  assert_eq!(elsewhere.verify(&key, false)?, Verification::Stamped, "and stamps it");

  assert!(elsewhere.get(&named("never")?.key())?.is_none());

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

  assert_eq!(tmp_entries(&store)?, 0, "no temporary pin left behind");

  store.unpin("z.last")?;
  assert!(matches!(store.unpin("z.last"), Err(StoreError::PinNotFound(name)) if name == "z.last"));
  assert_eq!(store.pins()?.len(), 1);

  Ok(())
}

#[cfg(unix)]
#[test]
fn pinning_a_name_to_the_key_it_already_holds_writes_nothing() -> TestResult {
  use std::os::unix::fs::MetadataExt;

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (one, two) = (Key::from_bytes([1; 32]), Key::from_bytes([2; 32]));
  let path = root.path().join("pins/latest");

  store.pin("latest", &one)?;

  let written = fs::metadata(&path)?.ino();
  store.pin("latest", &one)?;

  assert_eq!(
    fs::metadata(&path)?.ino(),
    written,
    "the same key: the pin file is left as it is"
  );

  store.pin("latest", &two)?;

  assert_ne!(
    fs::metadata(&path)?.ino(),
    written,
    "another key: a new file is renamed over the old one"
  );

  assert_eq!(store.pinned("latest")?, Some(two));

  // A pin that holds no key is written again, not trusted.
  fs::write(&path, "not a key")?;
  store.pin("latest", &two)?;

  assert_eq!(store.pinned("latest")?, Some(two));

  Ok(())
}

#[test]
fn a_manifest_in_another_format_is_left_alone_until_a_forced_verify_moves_it_aside() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let recipe = named("maintenance.format")?;
  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, writes("one"))?;

  // One flipped digit: the manifest now claims a format this build does not read.
  let path = artifact.dir.join("manifest.json");
  let text = fs::read_to_string(&path)?;
  fs::write(&path, text.replacen("\"format\": 1", "\"format\": 3", 1))?;

  let format = |result: Result<_, StoreError>| matches!(result, Err(StoreError::ManifestFormat { found: 3, .. }));

  assert!(format(
    store
      .get_or_create(&recipe, Determinism::Exact, writes("one"))
      .map(|_| ())
  ));
  assert!(format(store.verify(&artifact.key(), false).map(|_| ())));
  assert!(store.contains(&artifact.key()), "a plain read leaves it where it is");
  assert!(matches!(store.gc(COLLECT_ALL), Err(StoreError::GcRefused(_))));

  // Forced, it is quarantined like a corrupt artifact, and the store works again.
  assert!(matches!(
    store.verify(&artifact.key(), true),
    Err(StoreError::Corrupt { path, .. }) if path == "manifest.json"
  ));

  assert!(!store.contains(&artifact.key()));
  assert_eq!(entries(&store, "quarantine")?, 1);

  let (_, outcome) = store.get_or_create(&recipe, Determinism::Exact, writes("one"))?;

  assert_eq!(outcome, Outcome::Created);
  assert!(store.gc(REPORT_ALL).is_ok());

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
        .get_or_create(&named(kind)?, Determinism::Exact, writes(kind))?
        .0
        .key(),
    );
  }

  made.sort();

  // A file among the shards, a directory with a manifest whose name is no key, and a key's directory with no
  // manifest: none of them is a published artifact.
  let objects = root.path().join("objects");
  fs::write(objects.join("stray-file"), "")?;
  fs::create_dir_all(objects.join("ab/not-a-key"))?;
  fs::write(objects.join("ab/not-a-key/manifest.json"), "{}")?;
  fs::create_dir_all(object_dir(root.path(), &Key::from_bytes([0xcd; 32])))?;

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
  let (artifact, _) = store.get_or_create(&named("counted")?, Determinism::Exact, writes("12345"))?;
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
  store.get_or_create(&named("local")?, Determinism::Exact, writes("x"))?;

  assert_eq!(store.push()?, 0);
  assert_eq!(store.status()?.remote, None);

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
fn an_artifact_path_is_not_checked_against_the_manifest() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (artifact, _) = store.get_or_create(&named("paths")?, Determinism::Exact, writes("x"))?;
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
  let (artifact, _) = store.get_or_create(&named("manifest")?, Determinism::Exact, writes("held"))?;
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
        let recipe = named("crowded").map_err(|e| e.to_string())?;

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
