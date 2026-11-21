//! The walk asks the tier a window of keys per call and finds the same chain as when it asks key by key.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_store::{Claim, Claimed, Determinism, DirTier, Key, Manifest, Store, StoreError, Tier, write_file};

use super::{Sides, read};
use crate::artifacts::{produce, read_json, segment_recipe};
use crate::segment::{Ref, SEGMENT_JSON, SegmentFile};
use crate::testing::{self, EPOCH, Ending, Synthetic};

/// The lengths of the runs walked.
const LENGTHS: [u64; 5] = [1, 15, 16, 17, 40];

/// The segments of the run that holds a loser and a fork.
const BROKEN_SEGMENTS: u64 = 20;

/// The ordinal whose local copy loses to the tier's.
const LOSER_AT: u64 = 3;

/// The ordinal whose segment names another predecessor.
const FORK_AT: u64 = 17;

/// What a [`Counting`] tier was asked.
#[derive(Debug, Default)]
pub(crate) struct Counts {
  /// `manifest` calls.
  pub(crate) manifest: AtomicUsize,
  /// `has` calls.
  pub(crate) has: AtomicUsize,
  /// `fetch` calls.
  pub(crate) fetch: AtomicUsize,
  /// `manifests` calls: one per batch.
  pub(crate) manifests: AtomicUsize,
}

/// A [`DirTier`] that counts what it is asked; with `whole` false, every batch fails, so each key is asked alone.
#[derive(Debug)]
pub(crate) struct Counting {
  /// The tier it wraps.
  inner: DirTier,
  /// What it was asked.
  counts: Arc<Counts>,
  /// Whether a batch is answered.
  whole: bool,
}

impl Counting {
  /// Counts the tier folder `root`; batches are answered when `whole` holds.
  pub(crate) fn open(root: &Path, whole: bool) -> Result<(Self, Arc<Counts>), StoreError> {
    let counts = Arc::new(Counts::default());

    Ok((
      Self {
        inner: DirTier::open(root)?,
        counts: Arc::clone(&counts),
        whole,
      },
      counts,
    ))
  }
}

impl Tier for Counting {
  fn describe(&self) -> String {
    format!("counting {}", self.inner.describe())
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.counts.has.fetch_add(1, Ordering::Relaxed);
    self.inner.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.counts.manifest.fetch_add(1, Ordering::Relaxed);
    self.inner.manifest(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.counts.fetch.fetch_add(1, Ordering::Relaxed);
    self.inner.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.inner.publish(manifest, dir)
  }

  fn manifest_bytes(&self, key: &Key) -> Result<Option<Vec<u8>>, StoreError> {
    self.inner.manifest_bytes(key)
  }

  fn manifests(&self, keys: &[Key]) -> Vec<Result<Option<Manifest>, StoreError>> {
    self.counts.manifests.fetch_add(1, Ordering::Relaxed);

    if self.whole {
      return self.inner.manifests(keys);
    }

    keys
      .iter()
      .map(|_| {
        Err(StoreError::Io {
          path: std::path::PathBuf::from("batch"),
          source: std::io::Error::other("a batch the test refuses"),
        })
      })
      .collect()
  }

  fn claim(&self, name: &str, claim: &Claim) -> Result<Claimed, StoreError> {
    self.inner.claim(name, claim)
  }
}

/// A stopped synthetic run of `segments` segments of one unit each.
fn spec(seed: u64, segments: u64) -> Synthetic {
  Synthetic {
    seed,
    segments,
    units: 1,
    ending: Ending::Stopped,
    ..Synthetic::default()
  }
}

/// The keys of `run`'s segments up to `ordinal`, in order.
fn segment_keys(run: &Key, ordinal: u64) -> Result<Vec<Key>, StoreError> {
  let mut keys: Vec<Key> = Vec::new();

  for at in 0..=ordinal {
    keys.push(segment_recipe(run, at, keys.last().copied(), EPOCH)?.key());
  }

  Ok(keys)
}

/// Replaces the local copy of `run`'s segment at `ordinal` by one whose `segment.json` alone is `edit` of the stored
/// one: another output for the same key.
fn replace_segment(
  local: &Store,
  run: &Key,
  ordinal: u64,
  edit: impl FnOnce(&mut SegmentFile),
) -> Result<(), Box<dyn std::error::Error>> {
  let keys = segment_keys(run, ordinal)?;
  let key = keys[keys.len() - 1];
  let previous = keys.len().checked_sub(2).map(|at| keys[at]);

  let stored = local.get(&key)?.ok_or("the segment is stored")?;
  let mut file: SegmentFile = read_json(&stored, SEGMENT_JSON)?;
  edit(&mut file);
  let bytes = serde_json::to_vec_pretty(&file)?;

  assert!(local.set_aside(&key, &stored.manifest.output)?);

  let recipe = segment_recipe(run, ordinal, previous, EPOCH)?;
  produce(local, &recipe, Determinism::Recipe, move |dir| {
    Ok(vec![write_file(dir, SEGMENT_JSON, &bytes)?])
  })?;

  Ok(())
}

/// A store over `root` whose tier is `drive`, counted; batches answered when `whole` holds.
pub(crate) fn counted(root: &Path, drive: &Path, whole: bool) -> Result<(Store, Arc<Counts>), StoreError> {
  let (tier, counts) = Counting::open(drive, whole)?;

  Ok((Store::open(root)?.with_remote(tier), counts))
}

#[test]
fn the_walk_asks_the_tier_once_per_window() -> Result<(), Box<dyn std::error::Error>> {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let writer = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);

  // No segment at all: the first window finds nothing.
  let mut runs = vec![(0, testing::key(&spec(4_200, 1))?)];

  for (index, segments) in LENGTHS.into_iter().enumerate() {
    runs.push((segments, testing::run(&writer, &spec(4_201 + index as u64, segments))?));
  }

  assert!(writer.push()? > 0, "both sides hold every segment");

  for (segments, run) in runs {
    let (store, counts) = counted(root.path(), drive.path(), true)?;
    let chain = read(&store, &run, EPOCH, Sides::LocalAndTier)?;

    let probed = usize::try_from(segments)? + 1;

    assert_eq!(chain.links.len() as u64, segments);
    assert_eq!(
      counts.manifests.load(Ordering::Relaxed),
      probed.div_ceil(super::PROBE_WINDOW),
      "one batch per window for {segments} segments"
    );
    assert_eq!(counts.manifest.load(Ordering::Relaxed), 0, "no key is asked alone");
  }

  Ok(())
}

#[test]
fn a_windowed_walk_finds_the_same_chain() -> Result<(), Box<dyn std::error::Error>> {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let writer = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);
  let local = writer.without_tier();

  let mut runs = Vec::new();

  for (index, segments) in LENGTHS.into_iter().enumerate() {
    runs.push(testing::run(&writer, &spec(4_301 + index as u64, segments))?);
  }

  // A fork, on both sides: its segment names a predecessor the chain does not hold.
  let broken = testing::run(&writer, &spec(4_399, BROKEN_SEGMENTS))?;
  let elsewhere = Key::from(blake3::hash(b"a segment of another chain"));
  replace_segment(&local, &broken, FORK_AT, |file| {
    file.previous = file.previous.map(|previous| Ref {
      output: elsewhere,
      ..previous
    });
  })?;

  assert!(writer.push()? > 0);

  // A loser, local only: this store's copy holds another output than the tier's.
  replace_segment(&local, &broken, LOSER_AT, |file| file.lost.push(99))?;

  let (windowed, _) = counted(root.path(), drive.path(), true)?;
  let chain = read(&windowed, &broken, EPOCH, Sides::LocalAndTier)?;

  assert_eq!(chain.losers.first().map(|loser| loser.ordinal), Some(LOSER_AT));
  assert_eq!(chain.forks.first().map(|fork| fork.ordinal), Some(FORK_AT));
  assert_eq!(chain.links.len() as u64, BROKEN_SEGMENTS, "the walk goes on past both");

  runs.push(broken);

  for run in runs {
    let (windowed, batches) = counted(root.path(), drive.path(), true)?;
    let (alone, singles) = counted(root.path(), drive.path(), false)?;

    let found = read(&windowed, &run, EPOCH, Sides::LocalAndTier);
    let expected = read(&alone, &run, EPOCH, Sides::LocalAndTier);

    assert!(
      singles.manifest.load(Ordering::Relaxed) > 0,
      "the refused batches were asked key by key"
    );
    assert_eq!(batches.manifest.load(Ordering::Relaxed), 0);

    match (found, expected) {
      (Ok(found), Ok(expected)) => assert_eq!(found, expected, "the same chain"),
      (found, expected) => assert_eq!(format!("{found:?}"), format!("{expected:?}"), "the same failure"),
    }
  }

  Ok(())
}
