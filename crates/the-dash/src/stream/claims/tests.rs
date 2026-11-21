//! Tier claims are listed at most once per period, and the 1 Hz scan reads no tier manifest, alone or in a server.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use the_runs::testing::{self, Watched};
use the_store::{Claim, Claimed, DirTier, Key, Manifest, Store, StoreError, Tier};

use super::ClaimsCache;
use crate::DashOptions;
use crate::stream::tail::scan;
use support::{Checked, Events, PATIENCE, Trainer, every_state, get, options, release, serve};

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

#[test]
fn the_incremental_scan_reads_no_tier() -> Checked {
  /// Scans counted.
  const SCANS: u32 = 10;

  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let specs = every_state(780);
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
  let store = Store::open(root.path())?.with_remote(tier);

  let mut scanner = crate::stream::scan::Scanner::new();
  let start = Instant::now();

  for index in 0..SCANS {
    scanner.next(&store, start + Duration::from_secs(u64::from(index)))?;
    assert_eq!(scanner.summaries().len(), specs.len());
  }

  assert_eq!(seen.manifests.load(Ordering::SeqCst), 0, "no tier manifest");
  assert_eq!(seen.reads.load(Ordering::SeqCst), 0, "no read of the tier at all");
  assert_eq!(counted.load(Ordering::SeqCst), 0, "no claims listing");

  release(&specs)
}

/// A tier whose claims listing waits, as a slow mount's does: on `barrier` when one is set, else for `pause`.
#[derive(Clone)]
struct Slow {
  /// The tier it wraps.
  inner: Watched,
  /// What a listing waits on, both sides at once.
  barrier: Option<Arc<Barrier>>,
  /// How long a listing takes when there is no barrier.
  pause: Duration,
  /// Listings begun.
  begun: Arc<AtomicUsize>,
}

impl Tier for Slow {
  fn describe(&self) -> String {
    format!("slow {}", self.inner.describe())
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
    self.begun.fetch_add(1, Ordering::SeqCst);

    match &self.barrier {
      Some(barrier) => {
        barrier.wait();
        barrier.wait();
      }
      None => std::thread::sleep(self.pause),
    }

    self.inner.claims()
  }

  fn request(&self, name: &str, request: &[u8]) -> Result<bool, StoreError> {
    self.inner.request(name, request)
  }
}

#[test]
fn claims_are_read_at_once_while_a_listing_runs() -> Checked {
  let drive = tempfile::tempdir()?;
  let (watched, _) = Watched::open(drive.path())?;
  let barrier = Arc::new(Barrier::new(2));
  let tier = Slow {
    inner: watched,
    barrier: Some(Arc::clone(&barrier)),
    pause: Duration::ZERO,
    begun: Arc::new(AtomicUsize::new(0)),
  };
  let cache = Arc::new(ClaimsCache::new(Some(Arc::new(tier)), Duration::from_secs(30)));

  let listing = {
    let cache = Arc::clone(&cache);

    std::thread::spawn(move || cache.poll(Instant::now()))
  };

  // The listing is in the tier now, and stays there until the second wait.
  barrier.wait();

  let started = Instant::now();
  let listed = cache.listed();
  let held = cache.holds(&Key::from_bytes([3; 32]));
  let at = cache.listed_at_unix_ms();
  let took = started.elapsed();

  assert!(listed.is_empty() && !held && at.is_none(), "nothing listed yet");
  assert!(
    !cache.poll(Instant::now()),
    "a second listing waits out the period begun"
  );
  assert!(
    took < Duration::from_millis(100),
    "the reads waited {took:?} on the listing"
  );

  barrier.wait();
  assert!(
    listing.join().map_err(|_| "the listing panicked")?,
    "the listing listed"
  );
  assert!(cache.listed_at_unix_ms().is_some(), "and was kept");

  Ok(())
}

#[test]
fn a_slow_listing_never_delays_a_line() -> Checked {
  /// How long the tier's listing takes.
  const LISTING: Duration = Duration::from_secs(3);
  /// The bound a line comes within.
  const BOUND: Duration = Duration::from_secs(1);

  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let (watched, _) = Watched::open(drive.path())?;
  let begun = Arc::new(AtomicUsize::new(0));
  let tier = Slow {
    inner: watched,
    barrier: None,
    pause: LISTING,
    begun: Arc::clone(&begun),
  };

  let mut trainer = Trainer::start(
    &store,
    &testing::Synthetic {
      seed: 1851,
      ..testing::Synthetic::default()
    },
  )?;
  let run = trainer.run();
  let options = DashOptions {
    tier: Some(Arc::new(tier)),
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;
  let mut events = Events::open(&address, &format!("runs={}", &run.to_hex()[..16]), None)?;

  // The first listing begins at the scan thread's first tick and holds the tier for its whole length.
  let deadline = Instant::now() + PATIENCE;

  while begun.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
    std::thread::sleep(Duration::from_millis(10));
  }

  assert_eq!(begun.load(Ordering::SeqCst), 1, "a listing is in the tier");

  // Let the stream's opening and first scan go by, then write one line while the listing still holds the tier.
  std::thread::sleep(Duration::from_millis(300));
  let written = Instant::now();
  trainer.work(1)?;
  let seq = trainer.last_seq();

  let arrived = events.until(written + PATIENCE, |message| {
    message.event == "line" && message.json().is_ok_and(|data| data["seq"].as_u64() == Some(seq))
  });
  let took = written.elapsed();

  assert!(
    arrived.last().is_some_and(|message| message.event == "line"),
    "the line came"
  );
  assert!(
    took < BOUND,
    "the line came in {took:?}, beside a listing of {LISTING:?}"
  );
  assert!(took < LISTING, "before the listing ended");

  dashboard.stop()?;
  drop(trainer);

  Ok(())
}
