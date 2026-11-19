//! Tiers for tests: a [`DirTier`] that counts what it is asked, records the order of uploads, and fails uploads on
//! demand.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use the_store::{Claim, Claimed, DirTier, Key, Manifest, StoreError, Tier};

/// What a [`Watched`] tier saw, shared with the test that made it.
#[derive(Debug, Default)]
pub struct Seen {
  /// Calls to `has`, `manifest` and `fetch`: every read of an artifact.
  pub reads: AtomicUsize,
  /// Calls to `manifest` alone.
  pub manifests: AtomicUsize,
  /// Every upload, in order, with whether it went through.
  pub uploads: Mutex<Vec<(Key, bool)>>,
  /// Uploads still to fail: the next this many fail with an I/O error.
  pub failing: AtomicUsize,
}

impl Seen {
  /// The uploads so far, in order, with whether each went through.
  #[must_use]
  pub fn uploads(&self) -> Vec<(Key, bool)> {
    self
      .uploads
      .lock()
      .unwrap_or_else(std::sync::PoisonError::into_inner)
      .clone()
  }

  /// The keys uploaded, in order, those that failed left out.
  #[must_use]
  pub fn uploaded(&self) -> Vec<Key> {
    self
      .uploads()
      .into_iter()
      .filter_map(|(key, through)| through.then_some(key))
      .collect()
  }
}

/// A [`DirTier`] that tells a test what it was asked.
#[derive(Debug, Clone)]
pub struct Watched {
  /// The tier it wraps.
  inner: DirTier,
  /// What it saw.
  seen: Arc<Seen>,
}

impl Watched {
  /// Watches the tier folder `root`; returns the tier and what it will see.
  ///
  /// # Errors
  ///
  /// The errors of [`DirTier::open`].
  pub fn open(root: &Path) -> Result<(Self, Arc<Seen>), StoreError> {
    let seen = Arc::new(Seen::default());

    Ok((
      Self {
        inner: DirTier::open(root)?,
        seen: Arc::clone(&seen),
      },
      seen,
    ))
  }
}

impl Tier for Watched {
  fn describe(&self) -> String {
    format!("watched {}", self.inner.describe())
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.seen.reads.fetch_add(1, Ordering::Relaxed);
    self.inner.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.seen.reads.fetch_add(1, Ordering::Relaxed);
    self.seen.manifests.fetch_add(1, Ordering::Relaxed);
    self.inner.manifest(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.seen.reads.fetch_add(1, Ordering::Relaxed);
    self.inner.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    let fail = self
      .seen
      .failing
      .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(1))
      .is_ok();

    if let Ok(mut uploads) = self.seen.uploads.lock() {
      uploads.push((manifest.key, !fail));
    }

    if fail {
      return Err(StoreError::Io {
        path: dir.to_path_buf(),
        source: std::io::Error::other("a failure the test asked for"),
      });
    }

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
    self.inner.claims()
  }

  fn request(&self, name: &str, request: &[u8]) -> Result<bool, StoreError> {
    self.inner.request(name, request)
  }
}
