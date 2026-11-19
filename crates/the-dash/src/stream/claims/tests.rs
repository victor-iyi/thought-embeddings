//! Tier claims are listed at most once per period, and the 1 Hz scan reads no tier manifest, alone or in a server.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use the_runs::testing::{self, Watched};
use the_store::{Claim, Claimed, DirTier, Key, Manifest, Store, StoreError, Tier};

use super::ClaimsCache;
use crate::DashOptions;
use crate::stream::tail::scan;
use support::{Checked, Events, every_state, get, options, release, serve};

// The integration tests' helpers, compiled here too: these tests reach the crate's own claims cache and scan.
#[path = "../../../tests/support/mod.rs"]
mod support;

/// A tier that counts the claims listings and manifest reads it is asked for.
#[derive(Clone)]
struct Counting {
  /// The tier it wraps, which counts reads itself.
  inner: Watched,
  /// Calls to `claims`.
  claims: Arc<AtomicUsize>,
}

impl Tier for Counting {
  fn describe(&self) -> String {
    format!("counting {}", self.inner.describe())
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
    self.inner.publish(manifest, dir)
  }

  fn claim(&self, name: &str, claim: &Claim) -> Result<Claimed, StoreError> {
    self.inner.claim(name, claim)
  }

  fn renew(&self, name: &str, claim: &Claim) -> Result<Option<Vec<u8>>, StoreError> {
    self.inner.renew(name, claim)
  }

  fn release(&self, name: &str, owner: &str) -> Result<(), StoreError> {
    self.inner.release(name, owner)
  }

  fn claims(&self) -> Result<Vec<(String, Claim)>, StoreError> {
    self.claims.fetch_add(1, Ordering::SeqCst);
    self.inner.claims()
  }

  fn request(&self, name: &str, request: &[u8]) -> Result<bool, StoreError> {
    self.inner.request(name, request)
  }
}

#[test]
fn tier_claims_are_listed_at_most_once_in_thirty_seconds() -> Checked {
  let drive = tempfile::tempdir()?;
  let (watched, _) = Watched::open(drive.path())?;
  let counted = Arc::new(AtomicUsize::new(0));
  let tier = Counting {
    inner: watched,
    claims: Arc::clone(&counted),
  };

  // A clock this test moves: listings at 0 s, then not again before 30 s.
  let cache = ClaimsCache::new(Some(Arc::new(tier.clone())), Duration::from_secs(30));
  let start = Instant::now();

  for (after, lists) in [
    (0, true),
    (1, false),
    (15, false),
    (29, false),
    (30, true),
    (31, false),
    (59, false),
    (61, true),
  ] {
    assert_eq!(cache.poll(start + Duration::from_secs(after)), lists, "at {after} s");
  }

  assert_eq!(counted.load(Ordering::SeqCst), 3);

  // A server whose pages are asked for again and again lists once in its first seconds.
  counted.store(0, Ordering::SeqCst);
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let options = DashOptions {
    tier: Some(Arc::new(tier)),
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;

  for _ in 0..10 {
    for path in ["/api/devices", "/api/runs", "/api/now"] {
      assert_eq!(get(&address, path)?.status, 200);
    }

    std::thread::sleep(Duration::from_millis(250));
  }

  assert_eq!(
    counted.load(Ordering::SeqCst),
    1,
    "one listing, on the claims' own timer"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn the_one_hertz_scan_reads_no_tier_manifest() -> Checked {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let specs = every_state(740);
  testing::plan(
    &Store::open(root.path())?.with_remote(DirTier::open(drive.path())?),
    &specs,
  )?;

  let (watched, seen) = Watched::open(drive.path())?;
  let counted = Arc::new(AtomicUsize::new(0));
  let tier = Counting {
    inner: watched,
    claims: Arc::clone(&counted),
  };
  let store = Store::open(root.path())?.with_remote(tier.clone());

  for _ in 0..10 {
    assert_eq!(scan(&store)?.len(), specs.len());
  }

  assert_eq!(seen.manifests.load(Ordering::SeqCst), 0, "no tier manifest");
  assert_eq!(seen.reads.load(Ordering::SeqCst), 0, "no read of the tier at all");
  assert_eq!(counted.load(Ordering::SeqCst), 0, "no claims listing");

  // The server's own scans while a stream is open: still none.
  let (dashboard, address) = serve(&store, &options())?;
  let mut events = Events::open(&address, "runs=", None)?;
  let messages = events.until(Instant::now() + Duration::from_millis(2600), |_| false);

  assert!(messages.iter().any(|message| message.event == "runs"), "the scans ran");
  assert_eq!(
    seen.manifests.load(Ordering::SeqCst),
    0,
    "no tier manifest in the server's scans"
  );

  dashboard.stop()?;
  release(&specs)
}
