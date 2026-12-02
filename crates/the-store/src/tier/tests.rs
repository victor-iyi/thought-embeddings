//! The directory tier's file calls, counted by a probe on its mount: the bench rows' workloads, a lazy open, the
//! copy that hashes as it goes, and a manifest kept as the tier wrote it.

use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use super::DirTier;
use super::mount::{MKDIR, READ, STAT, WRITE};
use crate::io::{HASH, Lane, Permits, build_lane, pool};
use crate::testing::reads;
use crate::testing::tier::{Probe, SlowTier};
use crate::testing::{TestResult, bytes};
use crate::{
  Cancel, Claim, Claimed, Determinism, Key, Manifest, Outcome, Producer, Pushed, Recipe, Store, StoreError, Tier,
};

/// The fixed latency of the probe in the tests that need calls to overlap: long against waking a thread, short
/// enough that a test of 64 calls on one thread stays near a second.
pub(crate) const READ_LATENCY: Duration = Duration::from_millis(15);

/// Files in the large artifact of the counted rows.
const FILES: usize = 64;

/// Bytes in each of those files.
const FILE_BYTES: usize = 4 << 10;

/// Rounds of the race between an owner claiming its own lapsed claim again and another owner taking it over.
const RACE_ROUNDS: usize = 40;

/// How long a test waits for work that, stuck, would never end.
const PATIENCE: Duration = Duration::from_secs(60);

/// The recipe of the artifact `label`, number `turn`.
pub(crate) fn recipe(label: &str, turn: usize) -> Result<Recipe, StoreError> {
  Recipe::new("test.tier", Producer::built_in("test", "1")).params(&serde_json::json!({ "label": label, "turn": turn }))
}

/// Writes `files` files of `size` bytes into `dir`, each its own bytes.
pub(crate) fn write(dir: &Path, files: usize, size: usize) -> Result<(), crate::BoxError> {
  let pattern = bytes(size + files);

  for file in 0..files {
    std::fs::write(dir.join(format!("part-{file:03}.bin")), &pattern[file..file + size])?;
  }

  Ok(())
}

/// Publishes `recipe` with `files` files of `size` bytes to the tier `drive` from a store of its own, as another
/// machine would; returns its manifest.
pub(crate) fn on_drive(drive: &Path, recipe: &Recipe, files: usize, size: usize) -> Result<Manifest, StoreError> {
  let elsewhere = tempfile::tempdir().map_err(crate::error::io(drive))?;

  let (artifact, outcome) = Store::open(elsewhere.path())?
    .with_remote(DirTier::open(drive)?)
    .get_or_create(recipe, Determinism::Exact, |dir| write(dir, files, size))?;

  assert_eq!(outcome, Outcome::Created);

  Ok(artifact.manifest)
}

/// A store at `local` whose tier is the folder `drive`, its file calls counted by `mount` and its trait calls by
/// `calls`.
fn counted(local: &Path, drive: &Path, mount: &Probe, calls: &Probe) -> Result<Store, StoreError> {
  let tier = DirTier::open(drive)?.with_probe(mount.clone());

  Ok(Store::open(local)?.with_remote(SlowTier::new(tier, calls.clone())))
}

/// How many entries the folder `dir` holds.
fn entries(dir: &Path) -> Result<usize, std::io::Error> {
  Ok(std::fs::read_dir(dir)?.count())
}

/// One row's counts: mount calls and trait calls.
type Counts = (u64, u64);

/// `tier/remote-hit/64-files`: `get_or_create` (and `get`) of an artifact only the tier holds.
fn remote_hit() -> Result<[Counts; 2], Box<dyn std::error::Error>> {
  let drive = tempfile::tempdir()?;
  let recipe = recipe("remote-hit", 0)?;
  on_drive(drive.path(), &recipe, FILES, FILE_BYTES)?;

  let mut rows = [(0, 0); 2];

  for (row, by_get) in rows.iter_mut().zip([false, true]) {
    let local = tempfile::tempdir()?;
    let (mount, calls) = (Probe::default(), Probe::default());
    let store = counted(local.path(), drive.path(), &mount, &calls)?;

    if by_get {
      assert!(store.get(&recipe.key())?.is_some());
    } else {
      let (_, outcome) = store.get_or_create(&recipe, Determinism::Exact, |_| Err("must not run".into()))?;
      assert_eq!(outcome, Outcome::Fetched);
    }

    *row = (mount.total(), calls.total());
  }

  Ok(rows)
}

/// `tier/create/64-files`: `get_or_create` that makes the artifact, with an exact check of the tier.
fn create() -> Result<Counts, Box<dyn std::error::Error>> {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (mount, calls) = (Probe::default(), Probe::default());
  let store = counted(local.path(), drive.path(), &mount, &calls)?;

  let (_, outcome) = store.get_or_create(&recipe("create", 0)?, Determinism::Exact, |dir| {
    write(dir, FILES, FILE_BYTES)
  })?;

  assert_eq!(outcome, Outcome::Created);

  Ok((mount.total(), calls.total()))
}

/// `tier/publish/64-files`: `Store::push_one` of a large artifact the tier lacks; also its manifest reads.
fn publish() -> Result<(Counts, u64), Box<dyn std::error::Error>> {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (mount, calls) = (Probe::default(), Probe::default());
  let store = counted(local.path(), drive.path(), &mount, &calls)?;

  let (artifact, _) = store
    .without_tier()
    .get_or_create(&recipe("publish", 0)?, Determinism::Exact, |dir| {
      write(dir, FILES, FILE_BYTES)
    })?;

  let (mount_before, calls_before) = (mount.total(), calls.total());
  assert_eq!(store.push_one(&artifact.key())?, Pushed::Uploaded);

  Ok((
    (mount.total() - mount_before, calls.total() - calls_before),
    mount.count(READ),
  ))
}

#[test]
fn the_tier_rows_make_the_mount_calls_they_promise() -> TestResult {
  let n = FILES as u64;
  let [by_get_or_create, by_get] = remote_hit()?;

  // A remote hit: the manifest read once, each file read once as it is copied; `get` asks first whether the tier
  // has the key at all.
  assert_eq!(by_get_or_create, (n + 1, 2));
  assert_eq!(by_get, (n + 2, 3));

  // A create with an exact check: the miss and the check read the manifest; the upload makes its staging, writes
  // every file and the manifest, makes the key's shard and renames.
  assert_eq!(create()?, (n + 6, 3));

  // A push of one large artifact the tier lacks: two manifest reads (before and after), the upload in between.
  let (counts, manifest_reads) = publish()?;
  assert_eq!(counts, (n + 6, 3));
  assert_eq!(manifest_reads, 2);

  Ok(())
}

#[test]
fn opening_a_tier_makes_two_calls_and_a_new_one_its_marker_once() -> TestResult {
  let drive = tempfile::tempdir()?;

  for round in 0..2 {
    let probe = Probe::default();
    DirTier::open_with_probe(drive.path(), probe.clone())?;

    assert_eq!(
      probe.total(),
      3 - round,
      "round {round}: the marker is written by the open that makes the tier"
    );
    assert_eq!(probe.count(MKDIR), 2, "round {round}: `objects/` and `claims/`");
  }

  assert!(drive.path().join("objects").is_dir() && drive.path().join("claims").is_dir());
  assert!(drive.path().join(crate::TIER_MARKER).is_file());
  assert!(!drive.path().join("tmp").exists(), "made by the first upload");

  // A missing root costs one look more, and is never made.
  let probe = Probe::default();
  let missing = drive.path().join("not-mounted");

  assert!(matches!(
    DirTier::open_with_probe(&missing, probe.clone()),
    Err(StoreError::RemoteMissing(_))
  ));

  assert_eq!((probe.count(MKDIR), probe.count(STAT)), (1, 1));
  assert!(!missing.exists());

  Ok(())
}

#[test]
fn the_claim_probe_runs_once_across_clones() -> TestResult {
  let drive = tempfile::tempdir()?;
  let tier = DirTier::open(drive.path())?;
  let clone = tier.clone();

  assert!(tier.claims.get().is_none(), "not tested by the open");

  let mine = Claim {
    owner: "one".to_owned(),
    host: "host".to_owned(),
    pid: 1,
    expires_unix_ms: u64::MAX,
    note: Vec::new(),
  };

  assert_eq!(clone.claim("job", &mine)?, Claimed::Mine);
  assert_eq!(
    tier.claims.get(),
    Some(&true),
    "the clone's test is the original's answer"
  );
  assert_eq!(tier.claims()?.len(), 1);

  Ok(())
}

#[test]
fn a_tier_whose_root_was_removed_keeps_no_claims_and_makes_no_folder() -> TestResult {
  let drive = tempfile::tempdir()?;
  let root = drive.path().join("tier");
  std::fs::create_dir(&root)?;
  let tier = DirTier::open(&root)?;

  std::fs::remove_dir_all(&root)?;

  let mine = Claim {
    owner: "one".to_owned(),
    host: "host".to_owned(),
    pid: 1,
    expires_unix_ms: u64::MAX,
    note: Vec::new(),
  };

  assert_eq!(tier.claims()?, Vec::new());
  assert_eq!(tier.claim("job", &mine)?, Claimed::Unsupported);
  assert!(!root.exists(), "the root is not made again");

  Ok(())
}

#[test]
fn publishing_to_a_fresh_tier_makes_its_folders() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let tier = DirTier::open(drive.path())?;
  let store = Store::open(local.path())?.with_remote(tier.clone());

  let (artifact, _) = store
    .without_tier()
    .get_or_create(&recipe("fresh", 0)?, Determinism::Exact, |dir| {
      std::fs::create_dir_all(dir.join("deep/er"))?;
      std::fs::write(dir.join("deep/er/a.bin"), b"a")?;
      std::fs::write(dir.join("deep/b.bin"), b"b")?;

      Ok(())
    })?;

  assert!(!drive.path().join("tmp").exists());

  tier.publish_absent(&artifact.manifest, &artifact.dir)?;

  assert_eq!(
    entries(&drive.path().join("tmp"))?,
    0,
    "made for the upload, left empty"
  );
  assert_eq!(tier.manifest(&artifact.key())?.as_ref(), Some(&artifact.manifest));

  // A claim's request is written by way of `tmp/` too, and makes it when it is gone.
  std::fs::remove_dir(drive.path().join("tmp"))?;

  let mine = Claim {
    owner: "one".to_owned(),
    host: "host".to_owned(),
    pid: 1,
    expires_unix_ms: u64::MAX,
    note: Vec::new(),
  };

  tier.claim("job", &mine)?;
  assert!(tier.request("job", b"stop")?);
  assert_eq!(tier.renew("job", &mine)?, Some(b"stop".to_vec()));

  Ok(())
}

#[test]
fn a_fetched_copy_is_hashed_while_copied_and_never_read_back() -> TestResult {
  reads::record()?;

  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let recipe = recipe("hashed-once", 0)?;
  on_drive(drive.path(), &recipe, FILES, FILE_BYTES)?;

  let probe = Probe::default();
  let store = Store::open(local.path())?.with_remote(DirTier::open(drive.path())?.with_probe(probe.clone()));
  let (_, outcome) = store.get_or_create(&recipe, Determinism::Exact, |_| Err("must not run".into()))?;

  assert_eq!(outcome, Outcome::Fetched);
  assert_eq!(probe.count(READ), FILES as u64 + 1, "the manifest, then each file once");
  assert!(reads::under(local.path()).is_empty(), "nothing fetched is hashed again");

  let objects = drive.path().join("objects");
  assert_eq!(
    reads::under(&objects).len(),
    FILES,
    "each tier file hashed once, as it was copied"
  );

  assert_eq!(store.verify(&recipe.key(), false)?, crate::Verification::Stamped);

  Ok(())
}

#[test]
fn a_bad_file_stops_the_copy_and_is_a_miss() -> TestResult {
  let drive = tempfile::tempdir()?;
  let recipe = recipe("bad-file", 0)?;
  let manifest = on_drive(drive.path(), &recipe, FILES, FILE_BYTES)?;

  // The first file in the manifest's order, altered at the same size.
  let first = DirTier::open(drive.path())?
    .object_dir(&recipe.key())
    .join(&manifest.files[0].path);

  let mut altered = std::fs::read(&first)?;
  altered[0] ^= 1;
  std::fs::write(&first, altered)?;

  let local = tempfile::tempdir()?;
  let probe = Probe::default();
  let store = Store::open(local.path())?.with_remote(DirTier::open(drive.path())?.with_probe(probe.clone()));

  assert!(store.get(&recipe.key())?.is_none(), "a miss");
  assert_eq!(entries(&local.path().join("tmp"))?, 0, "its staging is gone");

  if pool(Lane::Leaf).current_num_threads() == 1 {
    assert_eq!(
      probe.count(READ),
      2,
      "the manifest and the first file: the copy stopped there"
    );
  }

  // On a lane of one thread, whatever this process's lanes are.
  let one = build_lane(Lane::Leaf, 1)?;
  let probe = Probe::default();
  let tier = DirTier::open(drive.path())?.with_probe(probe.clone());
  let dest = tempfile::tempdir()?;

  let fetched = tier.fetch_hashed_on(&recipe.key(), &manifest, dest.path(), &Cancel::new(), &one, &HASH);

  assert!(
    matches!(&fetched, Err(StoreError::Corrupt { path, .. }) if *path == manifest.files[0].path),
    "{fetched:?}"
  );

  assert_eq!(probe.count(READ), 1, "exactly one tier file was opened");

  Ok(())
}

#[test]
fn copies_finish_under_one_hash_permit_from_inside_apart() -> TestResult {
  let drive = tempfile::tempdir()?;
  let recipe = recipe("one-permit", 0)?;

  // Files past the size from which a hash would go parallel, so a pooled hash would be tempted.
  let manifest = on_drive(drive.path(), &recipe, FILES, 160 << 10)?;
  let tier = DirTier::open(drive.path())?;
  let dest = tempfile::tempdir()?;
  let (sender, receiver) = mpsc::channel();

  std::thread::scope(|scope| {
    scope.spawn(|| {
      // Not a lane: its threads may wait on any permit, which is what lets a count of one be tried here.
      let copied = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .map_err(|error| StoreError::Io {
          path: drive.path().to_owned(),
          source: std::io::Error::other(error),
        })
        .and_then(|leaf| {
          let one = Permits::new(1);

          crate::apart(|| tier.fetch_hashed_on(&recipe.key(), &manifest, dest.path(), &Cancel::new(), &leaf, &one))
            .map_err(crate::error::io(drive.path()))?
        });

      let _ = sender.send(copied);
    });

    let copied = receiver
      .recv_timeout(PATIENCE)
      .map_err(|_| "stuck: the copies never finished")?;
    assert!(copied?);

    Ok::<(), Box<dyn std::error::Error>>(())
  })?;

  assert_eq!(entries(dest.path())?, FILES);

  Ok(())
}

#[test]
fn every_leaf_thread_reads_at_once() -> TestResult {
  let drive = tempfile::tempdir()?;
  let recipe = recipe("wide", 0)?;
  let manifest = on_drive(drive.path(), &recipe, FILES, 64)?;

  let probe = Probe::new(READ_LATENCY);
  let tier = DirTier::open(drive.path())?.with_probe(probe.clone());
  let dest = tempfile::tempdir()?;

  assert!(tier.fetch_hashed(&recipe.key(), &manifest, dest.path(), &Cancel::new())?);

  assert_eq!(
    probe.most_in_flight_of(READ),
    pool(Lane::Leaf).current_num_threads().min(FILES)
  );

  Ok(())
}

#[test]
fn a_fetched_manifest_is_byte_identical_to_the_tiers() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let recipe = recipe("bytes", 0)?;
  let manifest = on_drive(drive.path(), &recipe, 2, 16)?;

  // Written by hand: no spaces, no line breaks, the keys sorted, none of which the store's own writing does.
  let theirs = serde_json::to_vec(&serde_json::to_value(&manifest)?)?;
  assert_ne!(theirs, serde_json::to_vec_pretty(&manifest)?);

  let held = DirTier::open(drive.path())?
    .object_dir(&recipe.key())
    .join("manifest.json");
  std::fs::write(&held, &theirs)?;

  let store = Store::open(local.path())?.with_remote(DirTier::open(drive.path())?);
  let artifact = store.get(&recipe.key())?.ok_or("fetched")?;

  assert_eq!(std::fs::read(artifact.dir.join("manifest.json"))?, theirs);
  assert_eq!(store.verify(&recipe.key(), false)?, crate::Verification::Stamped);
  assert_eq!(store.verify(&recipe.key(), true)?, crate::Verification::Hashed);

  Ok(())
}

/// The tier of the trait's example: forwards the four calls a tier must answer, counts fetches.
struct Counted {
  /// The tier every call goes to.
  inner: DirTier,
  /// Fetches asked for.
  fetches: std::sync::atomic::AtomicUsize,
}

impl Tier for Counted {
  fn describe(&self) -> String {
    format!("counted {}", self.inner.describe())
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.inner.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.inner.manifest(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.fetches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    self.inner.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.inner.publish(manifest, dir)
  }
}

#[test]
fn a_wrapper_tier_without_fetch_hashed_still_verifies() -> TestResult {
  let drive = tempfile::tempdir()?;
  let (sound, torn) = (recipe("wrapped", 0)?, recipe("wrapped", 1)?);
  on_drive(drive.path(), &sound, 3, 64)?;
  let manifest = on_drive(drive.path(), &torn, 3, 64)?;

  let tier = DirTier::open(drive.path())?;
  std::fs::write(tier.object_dir(&torn.key()).join(&manifest.files[1].path), [0_u8; 64])?;

  let local = tempfile::tempdir()?;
  let store = Store::open(local.path())?.with_remote(Counted {
    inner: tier,
    fetches: std::sync::atomic::AtomicUsize::new(0),
  });

  assert!(
    store.get(&sound.key())?.is_some(),
    "fetched through the wrapper's own fetch"
  );
  assert!(store.get(&torn.key())?.is_none(), "a corrupt file is a miss");
  assert_eq!(entries(&local.path().join("tmp"))?, 0);

  Ok(())
}

#[test]
fn a_cancel_during_a_copy_installs_nothing() -> TestResult {
  let drive = tempfile::tempdir()?;
  let recipe = recipe("cancelled", 0)?;
  on_drive(drive.path(), &recipe, FILES, 64)?;

  let local = tempfile::tempdir()?;
  let probe = Probe::new(READ_LATENCY);
  let store = Store::open(local.path())?.with_remote(DirTier::open(drive.path())?.with_probe(probe.clone()));
  let cancel = Cancel::new();

  let prefetched = std::thread::scope(|scope| {
    let fetching = scope.spawn(|| store.prefetch(&[recipe.key()], &cancel));

    // The manifest has been read and the first files are being copied.
    while probe.count(READ) < 2 {
      std::thread::yield_now();
    }

    cancel.cancel();
    fetching.join()
  });

  let prefetched = prefetched.map_err(|_| "the prefetch panicked")?;
  assert!(matches!(prefetched, Err(StoreError::Cancelled)), "{prefetched:?}");
  assert!(probe.count(READ) < FILES as u64 + 1, "the copy stopped early");

  assert!(!store.contains(&recipe.key()));
  assert_eq!(entries(&local.path().join("tmp"))?, 0);

  Ok(())
}

/// A tier whose manifest reads fail with a plain I/O error: a mount that drops for a moment.
struct Unreadable(DirTier);

impl Tier for Unreadable {
  fn describe(&self) -> String {
    "unreadable".to_owned()
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.0.has(key)
  }

  fn manifest(&self, _key: &Key) -> Result<Option<Manifest>, StoreError> {
    Err(StoreError::Io {
      path: "unreadable".into(),
      source: std::io::ErrorKind::TimedOut.into(),
    })
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.0.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.0.publish(manifest, dir)
  }
}

#[test]
fn an_exact_check_that_cannot_read_the_tier_installs_nothing() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(local.path())?.with_remote(Unreadable(DirTier::open(drive.path())?));
  let recipe = recipe("unchecked", 0)?;

  let made = store.get_or_create(&recipe, Determinism::Exact, |dir| write(dir, 4, 64));

  assert!(matches!(&made, Err(StoreError::Io { .. })), "{made:?}");
  assert!(!store.contains(&recipe.key()));
  assert_eq!(entries(&local.path().join("tmp"))?, 0);
  assert!(!DirTier::open(drive.path())?.has(&recipe.key())?, "nothing uploaded");

  Ok(())
}

#[test]
fn a_publish_writes_each_file_and_the_manifest_once() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (artifact, _) = Store::open(local.path())?
    .get_or_create(&recipe("written", 0)?, Determinism::Exact, |dir| write(dir, FILES, 64))?;

  let probe = Probe::new(Duration::ZERO);
  let tier = DirTier::open(drive.path())?.with_probe(probe.clone());
  tier.publish_absent(&artifact.manifest, &artifact.dir)?;

  assert_eq!(probe.count(WRITE), FILES as u64 + 1);
  assert_eq!(tier.manifest(&artifact.key())?.as_ref(), Some(&artifact.manifest));

  Ok(())
}

#[test]
fn a_claim_by_its_own_owner_never_writes_over_a_takeover() -> TestResult {
  let drive = tempfile::tempdir()?;
  let tier = DirTier::open(drive.path())?;

  let claim = |owner: &str, expires_unix_ms| Claim {
    owner: owner.to_owned(),
    host: "host".to_owned(),
    pid: 1,
    expires_unix_ms,
    note: Vec::new(),
  };

  let mut both = 0;

  for round in 0..RACE_ROUNDS {
    let name = format!("job.{round}");

    // The owner's claim has lapsed: the owner claims it again while another owner takes it over.
    assert_eq!(tier.claim(&name, &claim("owner", 1))?, Claimed::Mine);

    let start = std::sync::Barrier::new(2);

    let (again, takeover) = std::thread::scope(|scope| {
      let again = scope.spawn(|| {
        start.wait();
        tier.claim(&name, &claim("owner", u64::MAX))
      });

      let takeover = scope.spawn(|| {
        start.wait();
        tier.claim(&name, &claim("other", u64::MAX))
      });

      (again.join(), takeover.join())
    });

    let (again, takeover) = (again.map_err(|_| "panicked")??, takeover.map_err(|_| "panicked")??);
    let holders = [&again, &takeover]
      .iter()
      .filter(|answer| !matches!(answer, Claimed::Theirs(_)))
      .count();

    if holders > 1 {
      both += 1;
    }
  }

  assert_eq!(both, 0, "rounds in which both owners were told they hold the name");

  Ok(())
}
