//! Batches against the tier: prefetches that fetch a key once and leave room for short calls, pushes that answer by
//! index, and `push`, whose probes go side by side while its uploads keep their order.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::io::{Lane, pool};
use crate::testing::TestResult;
use crate::testing::tier::Probe;
use crate::tier::tests::{READ_LATENCY, on_drive, recipe, write};
use crate::{Cancel, Determinism, DirTier, Key, Manifest, Pushed, Store, StoreError, Tier};

/// The kind of call a directory tier's file read is counted under.
const READ: &str = "read";

/// The kind of call a look at one path is counted under.
const STAT: &str = "stat";

/// Artifacts the tier already holds in the push test.
const PRESENT: usize = 256;

/// Runs of a test whose answer must never change.
const RUNS: usize = 20;

/// How long a batch called on a call-lane thread may take before the test calls it stuck.
const ON_LANE_LIMIT: Duration = Duration::from_secs(30);

/// A store at `local` over the tier `drive`, its file calls counted by `probe`.
fn probed(local: &Path, drive: &Path, probe: &Probe) -> Result<Store, StoreError> {
  Ok(Store::open(local)?.with_remote(DirTier::open(drive)?.with_probe(probe.clone())))
}

#[test]
fn two_call_lane_tasks_on_one_key_fetch_it_once() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let recipe = recipe("twice", 0)?;
  let files = 8;
  on_drive(drive.path(), &recipe, files, 64)?;

  let probe = Probe::default();
  let store = probed(local.path(), drive.path(), &probe)?;

  assert_eq!(
    store.prefetch(&[recipe.key(), recipe.key()], &Cancel::new())?,
    [true, true]
  );
  assert_eq!(
    probe.count(READ),
    files as u64 + 1,
    "the manifest and each file, once in all"
  );

  Ok(())
}

#[test]
fn prefetch_rows_do_not_depend_on_threads() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(local.path())?.with_remote(DirTier::open(drive.path())?);

  let held = recipe("rows", 0)?;
  store
    .without_tier()
    .get_or_create(&held, Determinism::Exact, |dir| write(dir, 1, 8))?;

  let (first, second, absent) = (recipe("rows", 1)?, recipe("rows", 2)?, recipe("rows", 3)?);
  on_drive(drive.path(), &first, 2, 8)?;
  on_drive(drive.path(), &second, 2, 8)?;

  let keys = [first.key(), absent.key(), held.key(), second.key(), absent.key()];

  assert_eq!(store.prefetch(&keys, &Cancel::new())?, [true, false, true, true, false]);
  assert_eq!(
    store.prefetch(&keys, &Cancel::new())?,
    [true, false, true, true, false],
    "now all local"
  );
  assert_eq!(
    store.without_tier().prefetch(&keys, &Cancel::new())?,
    [true, false, true, true, false]
  );

  Ok(())
}

#[test]
fn a_short_call_is_served_while_a_long_prefetch_runs() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let keys: Vec<Key> = (0..16)
    .map(|turn| -> Result<Key, StoreError> {
      let recipe = recipe("long", turn)?;
      on_drive(drive.path(), &recipe, 2, 8)?;

      Ok(recipe.key())
    })
    .collect::<Result<_, _>>()?;

  let probe = Probe::new(READ_LATENCY);
  let store = probed(local.path(), drive.path(), &probe)?;

  let short = recipe("short", 0)?;
  store
    .without_tier()
    .get_or_create(&short, Determinism::Exact, |dir| write(dir, 1, 8))?;

  let (served, prefetched) = std::thread::scope(|scope| {
    let prefetching = scope.spawn(|| {
      let rows = store.prefetch(&keys, &Cancel::new());

      (rows, Instant::now())
    });

    // The prefetch is under way: its first key's tier calls have begun.
    while probe.total() == 0 {
      std::thread::yield_now();
    }

    let served = pool(Lane::Call).install(|| store.get(&short.key()).map(|found| (found.is_some(), Instant::now())));

    (served, prefetching.join())
  });

  let (found, served_at) = served?;
  let (rows, prefetched_at) = prefetched.map_err(|_| "the prefetch panicked")?;

  assert!(found);
  assert_eq!(rows?, vec![true; keys.len()]);
  assert!(
    served_at < prefetched_at,
    "the short call waited for the whole prefetch"
  );

  Ok(())
}

#[test]
fn a_cancelled_prefetch_returns_cancelled_and_installs_nothing() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let recipe = recipe("cancelled-early", 0)?;
  on_drive(drive.path(), &recipe, 2, 8)?;

  let probe = Probe::default();
  let store = probed(local.path(), drive.path(), &probe)?;
  let cancel = Cancel::new();
  cancel.cancel();

  assert!(matches!(
    store.prefetch(&[recipe.key()], &cancel),
    Err(StoreError::Cancelled)
  ));
  assert!(!store.contains(&recipe.key()));
  assert_eq!(probe.total(), 0, "the tier was not asked");
  assert_eq!(std::fs::read_dir(local.path().join("tmp"))?.count(), 0);

  Ok(())
}

// The lane has one thread when `THE_IO_CALLS=1`: a caller that handed its keys to the lane it stands on would wait
// for ever for the permit of a task that only its own thread could run. At any other size the test still checks that
// no key was handed to the lane.
#[test]
fn a_prefetch_and_a_push_from_a_call_lane_thread_finish_at_any_lane_size() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let fetched: Vec<Key> = (0..3)
    .map(|turn| -> Result<Key, StoreError> {
      let recipe = recipe("on-lane", turn)?;
      on_drive(drive.path(), &recipe, 2, 8)?;

      Ok(recipe.key())
    })
    .collect::<Result<_, _>>()?;

  let store = Store::open(local.path())?.with_remote(DirTier::open(drive.path())?);
  let mut pushed = Vec::new();

  for turn in 0..3 {
    let (artifact, _) =
      store
        .without_tier()
        .get_or_create(&recipe("on-lane-push", turn)?, Determinism::Exact, |dir| {
          write(dir, 1, 8)
        })?;
    pushed.push(artifact.key());
  }

  let (sender, receiver) = std::sync::mpsc::channel();
  let store = Arc::new(store);
  let on_lane = Arc::clone(&store);

  std::thread::spawn(move || {
    let rows = pool(Lane::Call).install(|| {
      let before = super::HANDED.get();
      let fetched = on_lane.prefetch(&fetched, &Cancel::new());
      let uploaded = on_lane.push_many(&pushed, &Cancel::new());
      let after = super::HANDED.get();

      (fetched, uploaded, [after[0] - before[0], after[1] - before[1]])
    });
    let _ = sender.send(rows);
  });

  let (fetched, uploaded, handed) = receiver
    .recv_timeout(ON_LANE_LIMIT)
    .map_err(|_| "a batch called on a call-lane thread never returned")?;

  assert_eq!(fetched?, [true; 3]);
  assert_eq!(uploaded?, vec![Pushed::Uploaded; 3]);

  // A lane of several threads finishes either way; only where the keys ran tells the two paths apart.
  assert_eq!(handed, [6, 0], "every key ran on the calling thread, none on its lane");

  Ok(())
}

#[test]
fn push_many_reports_the_lowest_failing_index() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(local.path())?.with_remote(DirTier::open(drive.path())?);

  let mut keys = Vec::new();

  for turn in 0..6 {
    let recipe = recipe("many", turn)?;

    // Every other key has no local copy: nothing to push.
    if turn % 2 == 0 {
      store
        .without_tier()
        .get_or_create(&recipe, Determinism::Exact, |dir| write(dir, 1, 8))?;
    }

    keys.push(recipe.key());
  }

  for run in 0..RUNS {
    let pushed = store.push_many(&keys, &Cancel::new());

    assert!(
      matches!(&pushed, Err(StoreError::NothingToPush { key }) if *key == keys[1]),
      "run {run}: {pushed:?}"
    );
  }

  assert!(
    DirTier::open(drive.path())?.has(&keys[0])?,
    "the key below the failure was pushed"
  );

  let sound = [keys[0], keys[2], keys[4]];
  assert_eq!(
    store.push_many(&sound, &Cancel::new())?,
    [Pushed::Same, Pushed::Uploaded, Pushed::Uploaded]
  );
  assert_eq!(
    store.without_tier().push_many(&sound, &Cancel::new())?,
    vec![Pushed::NoTier; 3]
  );

  Ok(())
}

#[test]
fn push_one_that_uploads_reads_the_tier_manifest_twice() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let probe = Probe::default();
  let store = probed(local.path(), drive.path(), &probe)?;

  let (artifact, _) = store
    .without_tier()
    .get_or_create(&recipe("pushed", 0)?, Determinism::Exact, |dir| write(dir, 3, 8))?;

  assert_eq!(store.push_one(&artifact.key())?, Pushed::Uploaded);
  assert_eq!(probe.count(READ), 2, "before the upload, and after it");

  assert_eq!(store.push_one(&artifact.key())?, Pushed::Same);
  assert_eq!(probe.count(READ), 3, "and once when the tier holds it already");

  Ok(())
}

#[test]
fn push_probes_256_present_keys_on_the_leaf_lane() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let seeding = Store::open(local.path())?.with_remote(DirTier::open(drive.path())?);

  // Side by side: each local publication's flush is the slow step, and flushes at once share the device's. The
  // tier gets them in one batch.
  let keys: Vec<Key> = (0..PRESENT)
    .into_par_iter()
    .map(|turn| -> Result<Key, StoreError> {
      let recipe = recipe("present", turn)?;
      seeding
        .without_tier()
        .get_or_create(&recipe, Determinism::Recipe, |dir| write(dir, 1, 8))?;

      Ok(recipe.key())
    })
    .collect::<Result<_, _>>()?;

  assert_eq!(
    seeding.push_many(&keys, &Cancel::new())?,
    vec![Pushed::Uploaded; PRESENT]
  );

  let probe = Probe::new(Duration::from_millis(1));
  let store = probed(local.path(), drive.path(), &probe)?;

  // One look per key, and one more at the tier's marker, which a push writes on a tier made before markers.
  assert_eq!(store.push()?, 0);
  assert_eq!(
    (probe.total(), probe.count(STAT)),
    (PRESENT as u64 + 1, PRESENT as u64 + 1),
    "one look per key and one at the marker"
  );

  if pool(Lane::Leaf).current_num_threads() > 1 {
    assert!(probe.most_in_flight_of(STAT) > 1, "the looks went side by side");
  }

  Ok(())
}

/// The keys a [`Failing`] tier was asked to upload, in order, shared with the test.
type Asked = Arc<Mutex<Vec<Key>>>;

/// A directory tier that records each upload asked of it and fails the one it is told to.
struct Failing {
  /// The tier every call goes to.
  inner: DirTier,
  /// The keys asked to be uploaded, in order; shared with the test.
  asked: Asked,
  /// Which upload, counting from 0, fails; `None` for none.
  fail: Option<usize>,
}

impl Failing {
  /// A tier over the folder `drive` that fails upload number `fail`; and the record of what it was asked.
  fn over(drive: &Path, fail: Option<usize>) -> Result<(Self, Asked), StoreError> {
    let asked = Arc::default();

    let tier = Self {
      inner: DirTier::open(drive)?,
      asked: Arc::clone(&asked),
      fail,
    };

    Ok((tier, asked))
  }
}

impl Tier for Failing {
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
    self.inner.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    let turn = {
      let mut asked = self.asked.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
      asked.push(manifest.key);

      asked.len() - 1
    };

    if self.fail == Some(turn) {
      return Err(StoreError::Io {
        path: dir.to_owned(),
        source: std::io::Error::other("a failure the test asked for"),
      });
    }

    self.inner.publish(manifest, dir)
  }
}

/// What `asked` holds now.
fn seen(asked: &Mutex<Vec<Key>>) -> Vec<Key> {
  asked.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
}

#[test]
fn push_keeps_its_order_and_stops_at_the_first_failed_upload() -> TestResult {
  let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let plain = Store::open(local.path())?;

  for turn in 0..4 {
    plain.get_or_create(&recipe("ordered", turn)?, Determinism::Exact, |dir| write(dir, 1, 8))?;
  }

  let order: Vec<Key> = plain.list()?.iter().map(|manifest| manifest.key).collect();

  let (failing, asked) = Failing::over(drive.path(), Some(1))?;
  let pushed = Store::open(local.path())?.with_remote(failing).push();

  assert!(matches!(pushed, Err(StoreError::Io { .. })), "{pushed:?}");
  assert_eq!(
    seen(&asked),
    order[..2],
    "oldest first; the ones after the failure are not tried"
  );

  let tier = DirTier::open(drive.path())?;
  let held: Vec<bool> = order.iter().map(|key| tier.has(key)).collect::<Result<_, _>>()?;
  assert_eq!(held, [true, false, false, false], "the one before it stays uploaded");

  let (sound, asked) = Failing::over(drive.path(), None)?;
  assert_eq!(Store::open(local.path())?.with_remote(sound).push()?, 3);
  assert_eq!(seen(&asked), order[1..], "the rest, in order");

  Ok(())
}
