//! A tier for this module's tests that logs, in order, what the worker's guarantees rest on: every publish (its key,
//! its kind, the run a segment belongs to), every claim release, and every manifest and fetch call. It also records
//! the pools a slot hands its runs' feeds.

use std::cell::RefCell;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use the_store::{Cancel, Claim, Claimed, DirTier, Key, Manifest, StoreError, Tier};

/// One call the tier answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Event {
  /// An artifact published (or replaced): its key, its kind, and for a segment the run it belongs to, in hex.
  Publish {
    /// The artifact's key.
    key: Key,
    /// Its recipe's kind.
    kind: String,
    /// The run a segment belongs to.
    run: Option<String>,
  },
  /// A claim given back, by its name.
  Release(String),
  /// One manifest asked for.
  Manifest,
  /// A batch of manifests asked for at once.
  Manifests(usize),
  /// One artifact fetched.
  Fetch(Key),
}

/// A [`DirTier`] whose calls are logged; clones share the log.
#[derive(Clone, Debug)]
pub(crate) struct Logged {
  /// The tier.
  inner: DirTier,
  /// What it answered, in order.
  log: Arc<Mutex<Vec<Event>>>,
  /// How long each publish waits before it starts: zero, except for a test that needs a slow upload.
  delay: Duration,
}

impl Logged {
  /// A logged tier in the folder `dir`, made when missing.
  pub(crate) fn open(dir: &Path) -> Result<Self, StoreError> {
    std::fs::create_dir_all(dir).map_err(|source| StoreError::Io {
      path: dir.to_path_buf(),
      source,
    })?;

    Ok(Self {
      inner: DirTier::open(dir)?,
      log: Arc::default(),
      delay: Duration::ZERO,
    })
  }

  /// The same tier, each publish waiting `delay` before it starts.
  pub(crate) fn with_delay(mut self, delay: Duration) -> Self {
    self.delay = delay;

    self
  }

  /// Everything logged so far.
  pub(crate) fn events(&self) -> Vec<Event> {
    self.log.lock().unwrap_or_else(PoisonError::into_inner).clone()
  }

  /// Forgets everything logged so far.
  pub(crate) fn clear(&self) {
    self.log.lock().unwrap_or_else(PoisonError::into_inner).clear();
  }

  /// The claims the tier holds now.
  pub(crate) fn claims_now(&self) -> Result<Vec<(String, Claim)>, StoreError> {
    self.inner.claims()
  }

  /// Logs `event`.
  fn push(&self, event: Event) {
    self.log.lock().unwrap_or_else(PoisonError::into_inner).push(event);
  }

  /// Waits out the delay, then logs the publish of `manifest`.
  fn published(&self, manifest: &Manifest) {
    if !self.delay.is_zero() {
      std::thread::sleep(self.delay);
    }

    let run = manifest
      .recipe
      .params
      .get("run")
      .and_then(|run| run.as_str())
      .map(str::to_owned);

    self.push(Event::Publish {
      key: manifest.key,
      kind: manifest.recipe.kind.clone(),
      run,
    });
  }
}

impl Tier for Logged {
  fn describe(&self) -> String {
    format!("logged {}", self.inner.describe())
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.inner.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.push(Event::Manifest);
    self.inner.manifest(key)
  }

  fn manifests(&self, keys: &[Key]) -> Vec<Result<Option<Manifest>, StoreError>> {
    self.push(Event::Manifests(keys.len()));
    self.inner.manifests(keys)
  }

  fn manifest_bytes(&self, key: &Key) -> Result<Option<Vec<u8>>, StoreError> {
    self.push(Event::Manifest);
    self.inner.manifest_bytes(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.push(Event::Fetch(*key));
    self.inner.fetch(key, dest)
  }

  fn fetch_hashed(&self, key: &Key, manifest: &Manifest, dest: &Path, cancel: &Cancel) -> Result<bool, StoreError> {
    self.push(Event::Fetch(*key));
    self.inner.fetch_hashed(key, manifest, dest, cancel)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.published(manifest);
    self.inner.publish(manifest, dir)
  }

  fn replace(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.published(manifest);
    self.inner.replace(manifest, dir)
  }

  fn publish_absent(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.published(manifest);
    self.inner.publish_absent(manifest, dir)
  }

  fn claim(&self, name: &str, claim: &Claim) -> Result<Claimed, StoreError> {
    self.inner.claim(name, claim)
  }

  fn renew(&self, name: &str, claim: &Claim) -> Result<Option<Vec<u8>>, StoreError> {
    self.inner.renew(name, claim)
  }

  fn release(&self, name: &str, owner: &str) -> Result<(), StoreError> {
    self.push(Event::Release(name.to_owned()));
    self.inner.release(name, owner)
  }

  fn claims(&self) -> Result<Vec<(String, Claim)>, StoreError> {
    self.inner.claims()
  }

  fn request(&self, name: &str, request: &[u8]) -> Result<bool, StoreError> {
    self.inner.request(name, request)
  }
}

thread_local! {
  /// The feed pools this thread's slot handed its runs, by address.
  static POOLS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Records that a run's feed was put on `pool`.
pub(crate) fn saw_pool(pool: &Arc<rayon::ThreadPool>) {
  POOLS.with(|pools| pools.borrow_mut().push(Arc::as_ptr(pool).addr()));
}

/// The pools recorded on this thread since the last call, by address.
pub(crate) fn pools_seen() -> Vec<usize> {
  POOLS.with(|pools| std::mem::take(&mut *pools.borrow_mut()))
}
