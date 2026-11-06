//! The remote tier under concurrency: one fetch per key per machine, uploads off the key lock, roots that must exist.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, mpsc};

use serde_json::json;
use zte_store::{BoxError, Determinism, DirTier, Key, Manifest, Outcome, Recipe, Store, StoreError, Tier, producer};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn recipe(kind: &str) -> Result<Recipe, StoreError> {
  Recipe::new(kind, producer!("test/tiers", 1)).params(&json!({}))
}

fn write_one(dir: &Path) -> Result<(), BoxError> {
  fs::write(dir.join("a.bin"), [7_u8; 4096])?;
  Ok(())
}

/// A [`DirTier`] that counts fetches and can hold an upload until it is released.
struct Watched {
  inner: DirTier,
  fetches: Arc<AtomicUsize>,
  hold_publish: Option<Mutex<mpsc::Receiver<()>>>,
  publishing: Option<Mutex<mpsc::Sender<()>>>,
}

impl Watched {
  fn new(inner: DirTier) -> Self {
    Self {
      inner,
      fetches: Arc::new(AtomicUsize::new(0)),
      hold_publish: None,
      publishing: None,
    }
  }
}

impl Tier for Watched {
  fn describe(&self) -> String {
    self.inner.describe()
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.inner.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.inner.manifest(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.fetches.fetch_add(1, Ordering::SeqCst);
    self.inner.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    if let (Some(started), Some(hold)) = (&self.publishing, &self.hold_publish) {
      let _ = started.lock().map(|sender| sender.send(()));
      let _ = hold.lock().map(|receiver| receiver.recv());
    }
    self.inner.publish(manifest, dir)
  }
}

#[test]
fn concurrent_requests_for_a_remote_artifact_fetch_it_once() -> TestResult {
  let remote = tempfile::tempdir()?;
  let (first, second) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let r = recipe("shared")?;
  Store::open(first.path())?
    .with_remote(DirTier::open(remote.path())?)
    .get_or_create(&r, Determinism::Exact, write_one)?;

  for round in 0..5 {
    let fresh = tempfile::tempdir_in(second.path())?;
    let watched = Watched::new(DirTier::open(remote.path())?);
    let fetches = Arc::clone(&watched.fetches);
    let store = Store::open(fresh.path())?.with_remote(watched);
    let barrier = Arc::new(Barrier::new(2));
    let workers: Vec<_> = (0..2)
      .map(|_| {
        let (store, r, barrier) = (store.clone(), r.clone(), Arc::clone(&barrier));
        std::thread::spawn(move || {
          barrier.wait();
          store
            .get_or_create(&r, Determinism::Exact, |_| -> Result<(), BoxError> {
              Err("must not produce".into())
            })
            .map(|(_, outcome)| outcome)
        })
      })
      .collect();
    let mut outcomes = Vec::new();
    for worker in workers {
      outcomes.push(worker.join().map_err(|_| "worker panicked")??);
    }
    outcomes.sort_by_key(|outcome| format!("{outcome:?}"));
    assert_eq!(outcomes, [Outcome::Fetched, Outcome::Hit], "round {round}");
    assert_eq!(fetches.load(Ordering::SeqCst), 1, "round {round}: one copy per machine");
  }
  Ok(())
}

#[test]
fn a_waiter_is_not_held_up_by_the_remote_upload() -> TestResult {
  let (root, remote) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (started_tx, started_rx) = mpsc::channel();
  let (release_tx, release_rx) = mpsc::channel();
  let mut watched = Watched::new(DirTier::open(remote.path())?);
  watched.publishing = Some(Mutex::new(started_tx));
  watched.hold_publish = Some(Mutex::new(release_rx));
  let store = Store::open(root.path())?.with_remote(watched);
  let r = recipe("upload")?;

  let producer = {
    let (store, r) = (store.clone(), r.clone());
    std::thread::spawn(move || {
      store
        .get_or_create(&r, Determinism::Exact, write_one)
        .map(|(_, outcome)| outcome)
    })
  };
  // The upload has started and is held: the key's lock (`locks/<key>.lock`) must already be free.
  started_rx.recv()?;
  let lock = fs::File::open(root.path().join("locks").join(format!("{}.lock", r.key())))?;
  assert!(lock.try_lock().is_ok(), "the key lock is held across the upload");
  drop(lock);
  let (_, outcome) = store.get_or_create(&r, Determinism::Exact, |_| -> Result<(), BoxError> {
    Err("must not produce".into())
  })?;
  assert_eq!(outcome, Outcome::Hit);
  release_tx.send(())?;
  assert_eq!(producer.join().map_err(|_| "producer panicked")??, Outcome::Created);
  assert!(
    DirTier::open(remote.path())?.has(&r.key())?,
    "the upload still completes"
  );
  Ok(())
}

#[test]
fn a_remote_root_must_be_absolute_and_already_exist() -> TestResult {
  let parent = tempfile::tempdir()?;
  let missing = parent.path().join("drive-not-mounted");
  assert!(matches!(DirTier::open(&missing), Err(StoreError::RemoteMissing(_))));
  assert!(!missing.exists(), "an unmounted remote is never created on local disk");
  assert!(matches!(
    DirTier::open("relative/remote"),
    Err(StoreError::RelativeRemote(_))
  ));
  let file = parent.path().join("a-file");
  fs::write(&file, b"x")?;
  assert!(matches!(DirTier::open(&file), Err(StoreError::RemoteMissing(_))));
  DirTier::open(parent.path())?;
  assert!(parent.path().join("objects").is_dir());
  Ok(())
}
