//! Behavioural tests for the store: each one exercises a promise the design makes.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::json;
use zte_store::{Determinism, DirTier, GcOptions, Outcome, Producer, Recipe, Store, StoreError, Verification};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn recipe(kind: &str, params: &serde_json::Value) -> Result<Recipe, StoreError> {
  Recipe::new(kind, Producer::built_in("test", "1")).params(params)
}

fn write(text: &'static str) -> impl FnOnce(&std::path::Path) -> Result<(), zte_store::BoxError> {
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
  let newer =
    Recipe::new("k", Producer::built_in("test", "2")).params(&json!({ "window": 350, "tasks": ["SR", "NR"] }))?;
  assert_ne!(a.key(), newer.key());
  assert_eq!(a.key().to_hex().parse::<zte_store::Key>()?, a.key());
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
  let (again, outcome) = store.get_or_create(&r, Determinism::Exact, |_| -> Result<(), zte_store::BoxError> {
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
  let (artifact, outcome) = b.get_or_create(&r, Determinism::Exact, |_| -> Result<(), zte_store::BoxError> {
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

  let hex = r.key().to_hex();
  fs::write(
    remote.path().join("objects").join(&hex[..2]).join(&hex).join("a.txt"),
    "bad",
  )?;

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
  let (input, _) = store.get_or_create(&recipe("input", &json!({}))?, Determinism::Exact, write("in"))?;
  let derived = recipe("derived", &json!({}))?.input(input.key());
  let (derived, _) = store.get_or_create(&derived, Determinism::Exact, write("out"))?;
  let (orphan, _) = store.get_or_create(&recipe("orphan", &json!({}))?, Determinism::Exact, write("x"))?;
  store.pin("berger-zab", &derived.key())?;
  fs::create_dir_all(root.path().join("tmp/abandoned"))?;

  let dry = store.gc(GcOptions {
    apply: false,
    staging_older_than: Duration::ZERO,
    min_age: Duration::ZERO,
  })?;
  assert_eq!(dry.kept, 2);
  assert_eq!(dry.unreachable, vec![orphan.key()]);
  assert!(store.contains(&orphan.key()));

  store.gc(GcOptions {
    apply: true,
    staging_older_than: Duration::ZERO,
    min_age: Duration::ZERO,
  })?;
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
  let shard = |k: zte_store::Key| remote.path().join("objects").join(&k.to_hex()[..2]).join(k.to_hex());
  fs::create_dir_all(shard(two.key()).parent().ok_or("no parent")?)?;
  fs::rename(shard(one.key()), shard(two.key()))?;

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
  let hex = r.key().to_hex();
  let target = root.path().join("objects").join(&hex[..2]).join(&hex);
  fs::create_dir_all(&target)?;
  fs::write(target.join("half-written"), "x")?;
  let (_, outcome) = store.get_or_create(&r, Determinism::Exact, write("whole"))?;
  assert_eq!(outcome, Outcome::Created);
  assert_eq!(
    fs::read_dir(root.path().join("tmp"))?.count(),
    0,
    "no staging left behind"
  );
  Ok(())
}

#[test]
fn a_rewrite_that_restores_size_and_mtime_is_still_caught() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (artifact, _) = store.get_or_create(&recipe("m", &json!({}))?, Determinism::Exact, write("hello"))?;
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
  let (young, _) = store.get_or_create(&recipe("young", &json!({}))?, Determinism::Exact, write("y"))?;
  let report = store.gc(GcOptions {
    apply: true,
    staging_older_than: Duration::ZERO,
    min_age: Duration::from_hours(1),
  })?;
  assert_eq!(report.spared, 1);
  assert!(store.contains(&young.key()));
  Ok(())
}

#[test]
fn a_dead_producer_does_not_leave_its_key_locked() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let r = recipe("crash", &json!({}))?;
  // A producer that panics unwinds and drops its lock; the operating system does the same for a killed process.
  let crashed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _ = store.get_or_create(&r, Determinism::Exact, |_| -> Result<(), zte_store::BoxError> {
      panic!("producer crashed")
    });
  }));
  assert!(crashed.is_err());
  let (_, outcome) = store.get_or_create(&r, Determinism::Exact, write("after"))?;
  assert_eq!(outcome, Outcome::Created);
  Ok(())
}
