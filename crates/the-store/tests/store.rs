//! Behavioural tests for the store: each one exercises a promise the store makes.

mod common;

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use common::{COLLECT_ALL, REPORT_ALL, TestResult, object_dir, recipe, tmp_entries};
use serde_json::json;
use the_store::{Determinism, DirTier, GcOptions, Outcome, Producer, Recipe, Store, StoreError, Verification};

/// A producer that writes a small tree: `a.txt` holding `text`, and a file one directory down.
fn write(text: &'static str) -> impl FnOnce(&std::path::Path) -> Result<(), the_store::BoxError> {
  move |dir| {
    fs::create_dir_all(dir.join("nested"))?;
    fs::write(dir.join("a.txt"), text)?;
    fs::write(dir.join("nested/b.bin"), [1_u8, 2, 3])?;

    Ok(())
  }
}

#[test]
fn key_ignores_parameter_order_but_not_values_or_versions() -> TestResult {
  let a = recipe("k", &json!({ "window": 350, "tasks": ["SR", "NR"] }))?;

  let mut b_params = serde_json::Map::new();
  b_params.insert("tasks".into(), json!(["SR", "NR"]));
  b_params.insert("window".into(), json!(350));

  let b = recipe("k", &serde_json::Value::Object(b_params))?;

  assert_eq!(a.key(), b.key());

  assert_ne!(
    a.key(),
    recipe("k", &json!({ "window": 128, "tasks": ["SR", "NR"] }))?.key()
  );

  // The same recipe from two versions of one producer: only the version differs.
  let version = |version: &str| {
    Recipe::new("k", Producer::built_in("test", version)).params(&json!({ "window": 350, "tasks": ["SR", "NR"] }))
  };

  assert_ne!(version("1")?.key(), version("2")?.key());
  assert_eq!(version("1")?.key(), version("1")?.key());
  assert_eq!(a.key().to_hex().parse::<the_store::Key>()?, a.key());

  Ok(())
}

#[test]
fn produces_once_then_hits() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("once", &json!({}))?;
  let (artifact, outcome) = store.get_or_create(&r, Determinism::Exact, write("hello"))?;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(fs::read_to_string(artifact.path("a.txt")?)?, "hello");
  assert_eq!(artifact.manifest.files.len(), 2);

  let (again, outcome) = store.get_or_create(&r, Determinism::Exact, |_| -> Result<(), the_store::BoxError> {
    panic!("must not run")
  })?;

  assert_eq!(outcome, Outcome::Hit);
  assert_eq!(again.manifest.output, artifact.manifest.output);

  Ok(())
}

#[test]
fn failed_producer_publishes_nothing() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("fails", &json!({}))?;

  let result = store.get_or_create(&r, Determinism::Exact, |dir| {
    fs::write(dir.join("partial.txt"), "half")?;
    Err("boom".into())
  });

  assert!(matches!(result, Err(StoreError::Producer { .. })));
  assert!(!store.contains(&r.key()));
  assert_eq!(store.status()?.artifacts, 0);

  Ok(())
}

#[test]
fn second_read_uses_the_stamp_and_corruption_is_quarantined() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("corrupt", &json!({}))?;
  let (artifact, _) = store.get_or_create(&r, Determinism::Exact, write("hello"))?;

  assert_eq!(store.verify(&r.key(), false)?, Verification::Stamped);
  assert_eq!(store.verify(&r.key(), true)?, Verification::Hashed);

  fs::write(artifact.path("a.txt")?, "HELLO")?;

  assert!(
    store.get(&r.key())?.is_none(),
    "a corrupt copy is quarantined and reported as absent"
  );

  assert!(!store.contains(&r.key()));
  assert_eq!(store.status()?.quarantined, 1);

  let (_, outcome) = store.get_or_create(&r, Determinism::Exact, write("hello"))?;
  assert_eq!(outcome, Outcome::Created);

  Ok(())
}

#[test]
fn concurrent_callers_run_the_producer_once() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("concurrent", &json!({}))?;
  let runs = Arc::new(AtomicUsize::new(0));

  let results: Vec<Result<Outcome, String>> = std::thread::scope(|scope| {
    let handles: Vec<_> = (0..8)
      .map(|_| {
        let (store, r, runs) = (&store, &r, Arc::clone(&runs));

        scope.spawn(move || {
          store
            .get_or_create(r, Determinism::Exact, |dir| {
              runs.fetch_add(1, Ordering::SeqCst);
              std::thread::sleep(Duration::from_millis(100));
              fs::write(dir.join("a.txt"), "x")?;

              Ok(())
            })
            .map(|(_, outcome)| outcome)
            .map_err(|e| e.to_string())
        })
      })
      .collect();

    handles
      .into_iter()
      .map(|handle| handle.join().unwrap_or_else(|_| Err("caller panicked".into())))
      .collect()
  });

  assert_eq!(runs.load(Ordering::SeqCst), 1);

  // Every caller gets the artifact: one created it, the other seven waited and were served the same copy.
  let outcomes: Vec<Outcome> = results.into_iter().collect::<Result<_, _>>()?;
  assert_eq!(outcomes.iter().filter(|o| **o == Outcome::Created).count(), 1);
  assert!(outcomes.iter().all(|o| matches!(o, Outcome::Created | Outcome::Hit)));
  assert_eq!(store.status()?.artifacts, 1);

  Ok(())
}

#[test]
fn a_second_machine_fetches_instead_of_recomputing() -> TestResult {
  let remote = tempfile::tempdir()?;
  let first = tempfile::tempdir()?;
  let second = tempfile::tempdir()?;
  let r = recipe("shared", &json!({ "subject": "ZAB" }))?;

  let a = Store::open(first.path())?.with_remote(DirTier::open(remote.path())?);
  a.get_or_create(&r, Determinism::Exact, write("from machine one"))?;

  let b = Store::open(second.path())?.with_remote(DirTier::open(remote.path())?);

  let (artifact, outcome) = b.get_or_create(&r, Determinism::Exact, |_| -> Result<(), the_store::BoxError> {
    panic!("must fetch")
  })?;

  assert_eq!(outcome, Outcome::Fetched);
  assert_eq!(fs::read_to_string(artifact.path("a.txt")?)?, "from machine one");

  assert_eq!(
    b.verify(&r.key(), false)?,
    Verification::Stamped,
    "a fetched copy is stamped once"
  );

  Ok(())
}

#[test]
fn a_torn_remote_copy_is_a_miss_not_a_result() -> TestResult {
  let remote = tempfile::tempdir()?;
  let first = tempfile::tempdir()?;
  let second = tempfile::tempdir()?;
  let r = recipe("torn", &json!({}))?;

  let a = Store::open(first.path())?.with_remote(DirTier::open(remote.path())?);
  a.get_or_create(&r, Determinism::Exact, write("good"))?;

  fs::write(object_dir(remote.path(), &r.key()).join("a.txt"), "bad")?;

  let b = Store::open(second.path())?.with_remote(DirTier::open(remote.path())?);
  let (artifact, outcome) = b.get_or_create(&r, Determinism::Exact, write("good"))?;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(fs::read_to_string(artifact.path("a.txt")?)?, "good");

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
fn push_uploads_only_what_the_remote_lacks() -> TestResult {
  let remote = tempfile::tempdir()?;
  let root = tempfile::tempdir()?;
  let local = Store::open(root.path())?;

  local.get_or_create(
    &recipe("offline", &json!({}))?,
    Determinism::Exact,
    write("made offline"),
  )?;

  let connected = Store::open(root.path())?.with_remote(DirTier::open(remote.path())?);
  assert_eq!(connected.push()?, 1);
  assert_eq!(connected.push()?, 0);

  Ok(())
}

#[test]
fn numbers_are_canonical_across_languages() -> TestResult {
  assert_eq!(
    recipe("k", &json!({ "window": 350 }))?.key(),
    recipe("k", &json!({ "window": 350.0 }))?.key()
  );

  assert_ne!(
    recipe("k", &json!({ "lr": 0.1 }))?.key(),
    recipe("k", &json!({ "lr": 0.100_000_01 }))?.key()
  );

  Ok(())
}

#[test]
fn a_remote_manifest_for_another_key_is_never_served() -> TestResult {
  let remote = tempfile::tempdir()?;
  let first = tempfile::tempdir()?;
  let a = Store::open(first.path())?.with_remote(DirTier::open(remote.path())?);
  let (one, _) = a.get_or_create(&recipe("one", &json!({}))?, Determinism::Exact, write("one"))?;
  let two = recipe("two", &json!({}))?;

  // Put artifact one's directory where artifact two belongs on the remote.
  let (from, to) = (
    object_dir(remote.path(), &one.key()),
    object_dir(remote.path(), &two.key()),
  );

  fs::create_dir_all(to.parent().ok_or("no parent")?)?;
  fs::rename(from, to)?;

  let second = tempfile::tempdir()?;
  let b = Store::open(second.path())?.with_remote(DirTier::open(remote.path())?);
  let (artifact, outcome) = b.get_or_create(&two, Determinism::Exact, write("two"))?;

  assert_eq!(outcome, Outcome::Created, "the misplaced copy is a miss, not a fetch");
  assert_eq!(fs::read_to_string(artifact.path("a.txt")?)?, "two");

  Ok(())
}

#[test]
fn paths_cannot_leave_an_artifact() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (artifact, _) = store.get_or_create(&recipe("p", &json!({}))?, Determinism::Exact, write("x"))?;

  for bad in ["../escape", "/etc/passwd", "", "manifest.json", "a/../../b"] {
    assert!(matches!(artifact.path(bad), Err(StoreError::InvalidPath(_))), "{bad:?}");
  }

  assert!(artifact.path("nested/b.bin")?.is_file());

  Ok(())
}

#[test]
fn a_leftover_directory_does_not_block_its_key() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("left", &json!({}))?;

  // A directory with no manifest where the artifact belongs: what an interrupted removal leaves.
  let target = object_dir(root.path(), &r.key());
  fs::create_dir_all(&target)?;
  fs::write(target.join("half-written"), "x")?;

  let (_, outcome) = store.get_or_create(&r, Determinism::Exact, write("whole"))?;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(tmp_entries(&store)?, 0, "no staging left behind");

  Ok(())
}

#[test]
fn a_rewrite_that_restores_size_and_mtime_is_still_caught() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (artifact, _) = store.get_or_create(&recipe("m", &json!({}))?, Determinism::Exact, write("hello"))?;

  // The same size, and the modification time put back: only the change time gives the rewrite away.
  let path = artifact.path("a.txt")?;
  let mtime = fs::metadata(&path)?.modified()?;
  fs::write(&path, "HELLO")?;
  fs::File::options().write(true).open(&path)?.set_modified(mtime)?;

  assert!(matches!(
    store.verify(&artifact.key(), false),
    Err(StoreError::Corrupt { .. })
  ));

  Ok(())
}

#[test]
fn an_added_file_is_caught_on_a_stamped_read() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (artifact, _) = store.get_or_create(&recipe("extra", &json!({}))?, Determinism::Exact, write("hello"))?;
  fs::write(artifact.dir.join("smuggled.txt"), "x")?;

  assert!(matches!(
    store.verify(&artifact.key(), false),
    Err(StoreError::Corrupt { .. })
  ));

  Ok(())
}

#[test]
fn a_truncated_manifest_is_quarantined_and_recomputed() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("trunc", &json!({}))?;
  let (artifact, _) = store.get_or_create(&r, Determinism::Exact, write("hello"))?;
  fs::write(artifact.dir.join("manifest.json"), "{\"format\":")?;

  let (_, outcome) = store.get_or_create(&r, Determinism::Exact, write("hello"))?;
  assert_eq!(outcome, Outcome::Created);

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
fn a_manifest_rewritten_behind_its_stamp_is_caught_and_quarantined() -> TestResult {
  type Tamper = fn(&mut the_store::Manifest);

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  // Each of these leaves a manifest that contradicts itself, so it is the manifest that is blamed, whatever the files
  // hold and whatever the stamp says.
  let cases: [(&str, Tamper, &str); 4] = [
    // A file's recorded hash changes: the output hash no longer summarises the list.
    (
      "file hash",
      |manifest| manifest.files[0].blake3 = the_store::Key::from(blake3::hash(b"other")),
      "manifest.json",
    ),
    // Only the output hash changes: every file matches, but `output` no longer summarises them.
    (
      "output",
      |manifest| manifest.output = the_store::Key::from(blake3::hash(b"other")),
      "manifest.json",
    ),
    // The same entries in another order: a group hash over them would differ.
    ("file order", |manifest| manifest.files.reverse(), "manifest.json"),
    // One entry listed twice.
    (
      "repeated file",
      |manifest| manifest.files.insert(0, manifest.files[0].clone()),
      "manifest.json",
    ),
  ];

  for (name, tamper, blamed) in cases {
    let (artifact, _) = store.get_or_create(
      &recipe("tampered", &json!({ "case": name }))?,
      Determinism::Exact,
      write(name),
    )?;

    assert_eq!(
      store.verify(&artifact.key(), false)?,
      Verification::Stamped,
      "{name}: stamped before"
    );

    let mut manifest = artifact.manifest.clone();
    tamper(&mut manifest);
    manifest.write(&artifact.dir)?;

    let result = store.verify(&artifact.key(), false);

    assert!(
      matches!(&result, Err(StoreError::Corrupt { path, .. }) if path == blamed),
      "{name}: {result:?}"
    );

    assert!(!store.contains(&artifact.key()), "{name}: not quarantined");
  }

  Ok(())
}

#[test]
fn a_manifest_rewritten_to_another_whole_one_voids_the_stamp_so_the_files_are_hashed_again() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (artifact, _) = store.get_or_create(&recipe("rewritten", &json!({}))?, Determinism::Exact, write("x"))?;

  assert_eq!(store.verify(&artifact.key(), false)?, Verification::Stamped);

  // Nothing a check could object to: only the bytes of the manifest differ from the ones the stamp recorded.
  let mut manifest = artifact.manifest.clone();
  manifest.wall_ms += 1;
  manifest.write(&artifact.dir)?;

  assert_eq!(
    store.verify(&artifact.key(), false)?,
    Verification::Hashed,
    "the stamp vouched for another manifest"
  );

  assert_eq!(store.verify(&artifact.key(), false)?, Verification::Stamped);

  Ok(())
}

#[test]
fn an_artifact_in_another_manifest_format_is_refused_and_left_where_it_is() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let other = recipe("other format", &json!({}))?;
  let (artifact, _) = store.get_or_create(&other, Determinism::Exact, write("x"))?;
  let (good, _) = store.get_or_create(&recipe("this format", &json!({}))?, Determinism::Exact, write("y"))?;

  let refused = |result: Result<(), StoreError>, what: &str| {
    assert!(
      matches!(&result, Err(StoreError::ManifestFormat { key, found: 2 }) if *key == artifact.key()),
      "{what}: {result:?}"
    );
  };

  // The same fields under another format number, then a later format's manifest that has none of this build's fields.
  let mut renumbered = artifact.manifest.clone();
  renumbered.format = 2;

  let planted = [
    serde_json::to_vec_pretty(&renumbered)?,
    br#"{ "format": 2, "identity": "something this build has never heard of" }"#.to_vec(),
  ];

  for text in planted {
    fs::write(artifact.dir.join("manifest.json"), text)?;

    // Only a forced verify moves it aside.
    refused(store.verify(&artifact.key(), false).map(|_| ()), "verify");
    refused(store.get(&artifact.key()).map(|_| ()), "get");
    refused(store.manifest(&artifact.key()).map(|_| ()), "manifest");

    refused(
      store.get_or_create(&other, Determinism::Exact, write("x")).map(|_| ()),
      "get_or_create",
    );

    assert!(
      artifact.dir.join("a.txt").is_file(),
      "another build's artifact is not moved aside"
    );

    assert_eq!(store.status()?.quarantined, 0);

    // Listings name it with the manifests they cannot read, and nothing is collected past it.
    let (manifests, unreadable) = store.scan()?;

    assert_eq!(manifests.iter().map(|m| m.key).collect::<Vec<_>>(), [good.key()]);
    assert_eq!(unreadable, [artifact.key()]);
    assert!(matches!(store.gc(GcOptions::default()), Err(StoreError::GcRefused(_))));
  }

  // A manifest that names no format, or is cut short, is still a torn manifest: quarantined.
  fs::write(artifact.dir.join("manifest.json"), br#"{ "format": 2, "#)?;

  assert!(matches!(
    store.verify(&artifact.key(), false),
    Err(StoreError::Corrupt { .. })
  ));

  assert_eq!(store.status()?.quarantined, 1);

  Ok(())
}

/// Copies the published directory of `artifact` (from the store `from`) to the same place under `to`'s root.
fn plant(artifact: &the_store::Artifact, from: &Store, to: &Store) -> Result<(), the_store::BoxError> {
  let target = to.root().join(artifact.dir.strip_prefix(from.root())?);

  for file in &artifact.manifest.files {
    let dest = target.join(&file.path);

    if let Some(parent) = dest.parent() {
      fs::create_dir_all(parent)?;
    }

    fs::copy(artifact.dir.join(&file.path), dest)?;
  }

  fs::copy(artifact.dir.join("manifest.json"), target.join("manifest.json"))?;

  Ok(())
}

#[test]
fn a_copy_another_store_installs_first_wins_and_an_exact_disagreement_is_an_error() -> TestResult {
  let (mine, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, other) = (Store::open(mine.path())?, Store::open(theirs.path())?);

  // Another store sharing this root without its locks publishes while this producer runs: its copy is kept.
  let r = recipe("race", &json!({ "case": "same" }))?;
  let (published, _) = other.get_or_create(&r, Determinism::Exact, write("same"))?;

  let (artifact, outcome) = store.get_or_create(&r, Determinism::Exact, |dir| {
    plant(&published, &other, &store)?;
    write("same")(dir)
  })?;

  assert_eq!(outcome, Outcome::Raced);

  assert_eq!(
    artifact.manifest, published.manifest,
    "theirs, created_unix_ms included"
  );

  // Their copy was hashed before it was kept, and stamped once it passed.
  assert_eq!(store.verify(&r.key(), false)?, Verification::Stamped);
  assert_eq!(tmp_entries(&store)?, 0);

  // Their copy is checked, not trusted: a damaged one is quarantined and this run publishes nothing.
  let r = recipe("race", &json!({ "case": "damaged" }))?;
  let (published, _) = other.get_or_create(&r, Determinism::Exact, write("same"))?;

  let result = store.get_or_create(&r, Determinism::Exact, |dir| {
    plant(&published, &other, &store)?;

    fs::write(
      store
        .root()
        .join(published.dir.strip_prefix(other.root())?)
        .join("a.txt"),
      "smae",
    )?;

    write("same")(dir)
  });

  assert!(
    matches!(&result, Err(StoreError::Corrupt { path, .. }) if path == "a.txt"),
    "{result:?}"
  );

  assert!(!store.contains(&r.key()));
  assert_eq!(tmp_entries(&store)?, 0);

  // Different bytes: an exact producer is an error, a recipe-deterministic one keeps theirs.
  for (determinism, case) in [(Determinism::Exact, "exact"), (Determinism::Recipe, "recipe")] {
    let r = recipe("race", &json!({ "case": case }))?;
    let (published, _) = other.get_or_create(&r, determinism, write("theirs"))?;

    let result = store.get_or_create(&r, determinism, |dir| {
      plant(&published, &other, &store)?;
      write("mine")(dir)
    });

    if determinism == Determinism::Exact {
      assert!(
        matches!(&result, Err(StoreError::Nondeterministic { key, local, remote })
          if *key == r.key() && *remote == published.manifest.output && local != remote),
        "{result:?}"
      );
    } else {
      let (artifact, outcome) = result?;

      assert_eq!(
        (outcome, artifact.manifest.output),
        (Outcome::Raced, published.manifest.output)
      );
    }

    assert_eq!(
      fs::read_to_string(
        store
          .root()
          .join(published.dir.strip_prefix(other.root())?)
          .join("a.txt")
      )?,
      "theirs"
    );

    assert_eq!(tmp_entries(&store)?, 0, "{case}");
  }

  Ok(())
}

#[test]
fn a_dead_producer_does_not_leave_its_key_locked() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("crash", &json!({}))?;

  // A producer that panics unwinds and drops its lock; the operating system does the same for a killed process.
  let crashed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _ = store.get_or_create(&r, Determinism::Exact, |_| -> Result<(), the_store::BoxError> {
      panic!("producer crashed")
    });
  }));

  assert!(crashed.is_err());

  let (_, outcome) = store.get_or_create(&r, Determinism::Exact, write("after"))?;
  assert_eq!(outcome, Outcome::Created);

  Ok(())
}
