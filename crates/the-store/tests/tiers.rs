//! The remote tier under concurrency: one fetch per key per machine, uploads off the key lock, roots that must exist.

mod common;

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, mpsc};

use common::{TestResult, lock_path, named, object_dir};
use the_store::{BoxError, Determinism, DirTier, Key, Manifest, Outcome, Store, StoreError, Tier};

/// A producer that writes one binary file of 4096 bytes, `a.bin`: big enough to tell a copy from a marker.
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
  let r = named("shared")?;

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
  let r = named("upload")?;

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

  let lock = fs::File::open(lock_path(root.path(), &r.key()))?;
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

#[test]
fn a_tier_copy_in_a_later_format_counts_as_complete_and_is_never_replaced() -> TestResult {
  let (remote, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (tier, artifact) = published(remote.path(), local.path())?;
  let held = object_dir(remote.path(), &artifact.key());

  // What a newer build might leave on a shared drive: its own format, and a file this build knows nothing of.
  let mut newer = artifact.manifest.clone();
  newer.format = 2;
  newer.write(&held)?;
  fs::write(held.join("newer.bin"), b"kept")?;

  assert_eq!(tier.manifest(&artifact.key())?.map(|manifest| manifest.format), Some(2));

  tier.publish(&artifact.manifest, &artifact.dir)?;

  assert_eq!(
    fs::read(held.join("newer.bin"))?,
    b"kept",
    "the newer build's copy is left alone"
  );
  assert_eq!(Manifest::read(&held)?.format, 2);
  assert_eq!(
    fs::read_dir(remote.path().join("tmp"))?.count(),
    0,
    "nothing was uploaded"
  );

  Ok(())
}

/// A tier holding one artifact published through a store, with that store's artifact.
fn published(remote: &Path, local: &Path) -> Result<(DirTier, the_store::Artifact), Box<dyn std::error::Error>> {
  let tier = DirTier::open(remote)?;
  let store = Store::open(local)?.with_remote(tier.clone());
  let (artifact, _) = store.get_or_create(&named("tier.one")?, Determinism::Exact, write_one)?;

  Ok((tier, artifact))
}

#[test]
fn an_empty_tier_has_nothing_and_fetches_nothing() -> TestResult {
  let remote = tempfile::tempdir()?;
  let tier = DirTier::open(remote.path())?;
  let key = named("tier.absent")?.key();

  assert!(!tier.has(&key)?);
  assert!(tier.manifest(&key)?.is_none());

  let dest = tempfile::tempdir()?;
  assert!(!tier.fetch(&key, dest.path())?);
  assert_eq!(fs::read_dir(dest.path())?.count(), 0);
  assert_eq!(tier.describe(), format!("dir:{}", remote.path().display()));

  Ok(())
}

#[test]
fn a_fetch_copies_every_file_and_the_manifest() -> TestResult {
  let (remote, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (tier, artifact) = published(remote.path(), local.path())?;

  assert_eq!(tier.manifest(&artifact.key())?.as_ref(), Some(&artifact.manifest));

  let dest = tempfile::tempdir()?;
  assert!(tier.fetch(&artifact.key(), dest.path())?);
  assert_eq!(fs::read(dest.path().join("a.bin"))?, [7_u8; 4096]);
  assert_eq!(Manifest::read_for(dest.path(), &artifact.key())?, artifact.manifest);

  Ok(())
}

#[test]
fn publishing_twice_leaves_the_first_copy_alone() -> TestResult {
  let (remote, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (tier, artifact) = published(remote.path(), local.path())?;
  let held = object_dir(remote.path(), &artifact.key()).join("a.bin");
  // A marker the second publish would overwrite if it copied again.
  fs::write(&held, b"marker")?;
  tier.publish(&artifact.manifest, &artifact.dir)?;

  assert_eq!(fs::read(&held)?, b"marker");

  assert_eq!(
    fs::read_dir(remote.path().join("tmp"))?.count(),
    0,
    "no upload left behind"
  );

  Ok(())
}

#[test]
fn publishing_replaces_a_partial_copy_or_one_for_another_key() -> TestResult {
  let (remote, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (tier, artifact) = published(remote.path(), local.path())?;
  let target = object_dir(remote.path(), &artifact.key());

  // An interrupted upload: files but no manifest.
  fs::remove_file(target.join("manifest.json"))?;
  assert!(!tier.has(&artifact.key())?);

  tier.publish(&artifact.manifest, &artifact.dir)?;
  assert_eq!(tier.manifest(&artifact.key())?.as_ref(), Some(&artifact.manifest));

  // A manifest that describes another artifact where this one belongs.
  let other = Store::open(local.path())?
    .get_or_create(&named("tier.other")?, Determinism::Exact, write_one)?
    .0;

  fs::copy(other.dir.join("manifest.json"), target.join("manifest.json"))?;

  assert!(matches!(
    tier.manifest(&artifact.key()),
    Err(StoreError::Corrupt { .. })
  ));

  tier.publish(&artifact.manifest, &artifact.dir)?;
  assert_eq!(tier.manifest(&artifact.key())?.as_ref(), Some(&artifact.manifest));
  assert_eq!(fs::read_dir(remote.path().join("tmp"))?.count(), 0);

  Ok(())
}

#[test]
fn a_remote_manifest_naming_a_path_outside_its_artifact_copies_nothing() -> TestResult {
  let (remote, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (tier, artifact) = published(remote.path(), local.path())?;
  // The recipe still hashes to the key, so only the path check stands between this manifest and the local disk.
  let mut hostile = artifact.manifest.clone();
  hostile.files[0].path = "../../escaped.bin".into();
  hostile.write(&object_dir(remote.path(), &artifact.key()))?;

  let dest = tempfile::tempdir()?;
  let staging = dest.path().join("staging");
  fs::create_dir(&staging)?;

  assert!(matches!(
    tier.fetch(&artifact.key(), &staging),
    Err(StoreError::InvalidPath(_))
  ));

  assert_eq!(fs::read_dir(&staging)?.count(), 0);
  assert!(!dest.path().join("escaped.bin").exists());

  Ok(())
}

#[test]
fn a_fetch_of_a_remote_manifest_for_another_key_copies_nothing() -> TestResult {
  let (remote, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (tier, artifact) = published(remote.path(), local.path())?;

  // Another artifact's manifest (same file list, valid paths) where this key's belongs.
  let other = Store::open(local.path())?
    .get_or_create(&named("tier.impostor")?, Determinism::Exact, write_one)?
    .0;

  other.manifest.write(&object_dir(remote.path(), &artifact.key()))?;

  let dest = tempfile::tempdir()?;

  assert!(matches!(
    tier.fetch(&artifact.key(), dest.path()),
    Err(StoreError::Corrupt { key, .. }) if key == artifact.key()
  ));

  assert_eq!(
    fs::read_dir(dest.path())?.count(),
    0,
    "copied before the manifest was checked"
  );

  Ok(())
}
