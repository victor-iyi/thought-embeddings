//! A failed push is tried again on a timer, with no new work, before anything after it; the wait doubles up to a
//! bound and starts over after a push goes through.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use the_store::{Key, Store};

use super::worker::{Drained, backoff, failed_in_row};
use super::{RETRY_FIRST, RETRY_MAX, Uploader};
use crate::segment::chain::{self, Sides};
use crate::testing::{self, EPOCH, Ending, Seen, Synthetic, Watched};

/// The first wait before a retry in these tests.
const QUICK_RETRY: Duration = Duration::from_millis(20);

/// How long a test waits for the uploads it expects.
const PATIENCE: Duration = Duration::from_secs(10);

/// A store whose tier is a [`Watched`] folder, and what the tier sees.
fn watched(root: &Path, drive: &Path) -> Result<(Store, Arc<Seen>), the_store::StoreError> {
  let (tier, seen) = Watched::open(drive)?;

  Ok((Store::open(root)?.with_remote(tier), seen))
}

/// The segment keys of a stopped run of `segments` segments written into `store`, in chain order.
fn segments(store: &Store, segments: u64, seed: u64) -> Result<Vec<Key>, Box<dyn std::error::Error>> {
  let spec = Synthetic {
    seed,
    segments,
    units: 1,
    ending: Ending::Stopped,
    ..Synthetic::default()
  };
  let run = testing::run(store, &spec)?;
  let chain = chain::read(&store.without_tier(), &run, EPOCH, Sides::Local)?;

  Ok(chain.links.iter().map(|link| link.key).collect())
}

/// Waits until `seen` holds `count` uploads, and returns them.
fn uploads(seen: &Seen, count: usize) -> Vec<(Key, bool)> {
  let started = Instant::now();

  while seen.uploads().len() < count && started.elapsed() < PATIENCE {
    std::thread::sleep(Duration::from_millis(5));
  }

  seen.uploads()
}

#[test]
fn a_failed_upload_is_retried_without_new_work() -> Result<(), Box<dyn std::error::Error>> {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, seen) = watched(root.path(), drive.path())?;
  let links = segments(&store, 1, 4_700)?;

  seen.failing.store(1, Ordering::Relaxed);

  let uploader = Uploader::start_paced(&store, 0, QUICK_RETRY);
  uploader.segment(links[0], None, None);

  assert_eq!(
    uploads(&seen, 2),
    [(links[0], false), (links[0], true)],
    "tried again alone"
  );
  assert!(uploader.settle(PATIENCE));
  assert_eq!((uploader.counts().failed, uploader.counts().uploaded), (1, 1));

  Ok(())
}

#[test]
fn a_retry_keeps_the_chain_order() -> Result<(), Box<dyn std::error::Error>> {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, seen) = watched(root.path(), drive.path())?;
  let links = segments(&store, 3, 4_701)?;

  let uploader = Uploader::start_paced(&store, 0, QUICK_RETRY);
  uploader.segment(links[0], None, None);
  assert!(uploader.settle(PATIENCE));

  // The second segment fails twice; the third waits behind it.
  seen.failing.store(2, Ordering::Relaxed);
  uploader.segment(links[1], None, None);
  uploader.segment(links[2], None, None);

  assert_eq!(
    uploads(&seen, 5),
    [
      (links[0], true),
      (links[1], false),
      (links[1], false),
      (links[1], true),
      (links[2], true),
    ]
  );
  assert_eq!(uploader.counts().failed, 2, "each failed try counts");

  Ok(())
}

#[test]
fn the_backoff_is_bounded_and_resets() {
  assert_eq!(
    backoff(RETRY_FIRST, 1),
    RETRY_FIRST,
    "the first retry waits the first delay"
  );
  assert_eq!(backoff(RETRY_FIRST, 2), RETRY_FIRST * 2, "then twice as long");
  assert_eq!(backoff(RETRY_FIRST, 3), RETRY_FIRST * 4);
  assert_eq!(backoff(RETRY_FIRST, 100), RETRY_MAX, "never above the bound");
  assert_eq!(backoff(RETRY_FIRST, u32::MAX), RETRY_MAX);

  let failed = Drained {
    pushed: false,
    failed: true,
  };
  let pushed_then_failed = Drained {
    pushed: true,
    failed: true,
  };

  assert_eq!(failed_in_row(5, failed), 6, "a failure adds one");
  assert_eq!(
    failed_in_row(5, pushed_then_failed),
    1,
    "a push that went through starts over"
  );
  assert_eq!(failed_in_row(5, Drained::default()), 0, "nothing failed");
}
