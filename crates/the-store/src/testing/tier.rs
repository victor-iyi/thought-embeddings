//! A tier that counts every call and waits a fixed latency for each, so a test can prove how many calls a store made
//! and what a slow mount costs, exactly.
//!
//! [`Probe`] is the one mechanism: it counts calls by kind, delays each, and records how many were in flight at once.
//! [`SlowTier`] wraps any [`Tier`] and sends each method through a probe under a kind of its own ([`kind`]).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::{Cancel, Claim, Claimed, Key, Manifest, StoreError, Tier};

/// The kinds of call the store's tiers make; [`SlowTier`] uses one per [`Tier`] method.
pub mod kind {
  /// [`Tier::has`](crate::Tier::has).
  pub const HAS: &str = "has";
  /// [`Tier::manifest`](crate::Tier::manifest).
  pub const MANIFEST: &str = "manifest";
  /// [`Tier::fetch`](crate::Tier::fetch).
  pub const FETCH: &str = "fetch";
  /// [`Tier::publish`](crate::Tier::publish), [`Tier::publish_absent`](crate::Tier::publish_absent) and
  /// [`Tier::replace`](crate::Tier::replace).
  pub const PUBLISH: &str = "publish";
  /// [`Tier::claim`](crate::Tier::claim).
  pub const CLAIM: &str = "claim";
  /// [`Tier::renew`](crate::Tier::renew).
  pub const RENEW: &str = "renew";
  /// [`Tier::release`](crate::Tier::release).
  pub const RELEASE: &str = "release";
  /// [`Tier::claims`](crate::Tier::claims).
  pub const CLAIMS: &str = "claims";
  /// [`Tier::request`](crate::Tier::request).
  pub const REQUEST: &str = "request";
  /// [`Tier::manifest_bytes`](crate::Tier::manifest_bytes).
  pub const MANIFEST_BYTES: &str = "manifest_bytes";
  /// [`Tier::manifests`](crate::Tier::manifests).
  pub const MANIFESTS: &str = "manifests";
  /// [`Tier::fetch_hashed`](crate::Tier::fetch_hashed).
  pub const FETCH_HASHED: &str = "fetch_hashed";
  /// The name of [`Tier::publish_absent`](crate::Tier::publish_absent); [`SlowTier`](super::SlowTier) counts it
  /// under [`PUBLISH`], so the count of uploads stays one number.
  pub const PUBLISH_ABSENT: &str = "publish_absent";
}

/// What a probe has seen; only ever touched under its lock, and never across a delayed or wrapped call.
#[derive(Debug, Default)]
struct State {
  /// Calls begun, by kind.
  counts: BTreeMap<&'static str, u64>,
  /// Calls begun, in all.
  total: u64,
  /// Calls running now, by kind.
  running: BTreeMap<&'static str, usize>,
  /// Calls running now, in all.
  running_all: usize,
  /// The most calls that ran at once, by kind.
  most: BTreeMap<&'static str, usize>,
  /// The most calls that ran at once, in all.
  most_all: usize,
}

/// A probe's shared part: its latency and its counters.
#[derive(Debug, Default)]
struct Inner {
  /// What each call waits before it runs.
  latency: Duration,
  /// The counters.
  state: Mutex<State>,
}

/// Counts calls by kind, waits a fixed latency in each and records how many ran at once.
///
/// A clone shares the counters. Counts only grow (there is no reset), so a reader takes them before and after.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "testing")]
/// # fn main() {
/// use std::time::Duration;
///
/// use the_store::testing::tier::Probe;
///
/// let probe = Probe::new(Duration::ZERO);
/// assert_eq!(probe.call("read", || 7), 7);
/// assert_eq!((probe.count("read"), probe.total(), probe.most_in_flight()), (1, 1, 1));
/// # }
/// # #[cfg(not(feature = "testing"))]
/// # fn main() {}
/// ```
#[derive(Clone, Debug, Default)]
pub struct Probe {
  /// The shared counters and latency.
  inner: Arc<Inner>,
}

/// Leaves the in-flight counts when dropped, so a call that panics leaves nothing running.
struct Running<'a> {
  /// The probe the call counted itself in.
  probe: &'a Probe,
  /// The call's kind.
  kind: &'static str,
}

impl Drop for Running<'_> {
  fn drop(&mut self) {
    let mut state = self.probe.lock();

    state.running_all = state.running_all.saturating_sub(1);

    if let Some(running) = state.running.get_mut(self.kind) {
      *running = running.saturating_sub(1);
    }
  }
}

impl Probe {
  /// A probe whose every call waits `latency` before it runs; zero waits not at all.
  #[must_use]
  pub fn new(latency: Duration) -> Self {
    Self {
      inner: Arc::new(Inner {
        latency,
        state: Mutex::default(),
      }),
    }
  }

  /// What each call waits before it runs.
  #[must_use]
  pub fn latency(&self) -> Duration {
    self.inner.latency
  }

  /// Counts a call of `kind`, marks it in flight, waits the latency, runs `work` and leaves flight again.
  ///
  /// The counter lock is held for each update only, never across the wait or `work`, so calls overlap and a call
  /// made inside `work` does not deadlock. The call leaves flight also when `work` panics.
  ///
  /// # Panics
  ///
  /// Only when `work` does.
  pub fn call<T>(&self, kind: &'static str, work: impl FnOnce() -> T) -> T {
    {
      let mut state = self.lock();

      *state.counts.entry(kind).or_default() += 1;
      state.total += 1;
      state.running_all += 1;

      let running = {
        let running = state.running.entry(kind).or_default();
        *running += 1;
        *running
      };

      let most = state.most.entry(kind).or_default();
      *most = (*most).max(running);

      state.most_all = state.most_all.max(state.running_all);
    }

    let _running = Running { probe: self, kind };

    if !self.inner.latency.is_zero() {
      std::thread::sleep(self.inner.latency);
    }

    work()
  }

  /// How many calls of `kind` have begun.
  #[must_use]
  pub fn count(&self, kind: &str) -> u64 {
    self.lock().counts.get(kind).copied().unwrap_or(0)
  }

  /// How many calls of any kind have begun.
  #[must_use]
  pub fn total(&self) -> u64 {
    self.lock().total
  }

  /// How many calls of each kind have begun; kinds never seen are absent.
  #[must_use]
  pub fn counts(&self) -> BTreeMap<&'static str, u64> {
    self.lock().counts.clone()
  }

  /// The most calls of any kind that were in flight at once.
  #[must_use]
  pub fn most_in_flight(&self) -> usize {
    self.lock().most_all
  }

  /// The most calls of `kind` that were in flight at once.
  #[must_use]
  pub fn most_in_flight_of(&self, kind: &str) -> usize {
    self.lock().most.get(kind).copied().unwrap_or(0)
  }

  /// The counters; a panic elsewhere never loses them, because every update leaves them whole.
  fn lock(&self) -> MutexGuard<'_, State> {
    self.inner.state.lock().unwrap_or_else(PoisonError::into_inner)
  }
}

/// A [`Tier`] that sends every call to the tier it wraps through a [`Probe`].
///
/// It counts [`Tier`] method calls. Calls inside one method (the file copies of one [`DirTier`](crate::DirTier)
/// fetch, say) are invisible to a wrapper.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "testing")]
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use std::time::Duration;
///
/// use the_store::testing::tier::{Probe, SlowTier, kind};
/// use the_store::{Determinism, DirTier, Producer, Recipe, Store};
///
/// let (drive, laptop) = (tempfile::tempdir()?, tempfile::tempdir()?);
/// let probe = Probe::new(Duration::from_millis(1));
/// let store = Store::open(laptop.path())?.with_remote(SlowTier::new(DirTier::open(drive.path())?, probe.clone()));
///
/// let recipe = Recipe::new("demo.slow", Producer::built_in("doc-example", "1"));
/// store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x.txt"), "x")?))?;
///
/// // The store asked its remote tier, and each ask is counted under its kind.
/// assert!(probe.count(kind::PUBLISH) >= 1);
/// assert_eq!(probe.total(), probe.counts().values().sum::<u64>());
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "testing"))]
/// # fn main() {}
/// ```
#[derive(Clone, Debug)]
pub struct SlowTier<T> {
  /// The tier that answers.
  inner: T,
  /// What counts and delays each call.
  probe: Probe,
}

impl<T: Tier> SlowTier<T> {
  /// Wraps `inner`; every call it answers goes through `probe`.
  #[must_use]
  pub fn new(inner: T, probe: Probe) -> Self {
    Self { inner, probe }
  }

  /// The probe that counts this tier's calls.
  #[must_use]
  pub fn probe(&self) -> &Probe {
    &self.probe
  }

  /// The tier that answers.
  #[must_use]
  pub fn inner(&self) -> &T {
    &self.inner
  }
}

impl<T: Tier> Tier for SlowTier<T> {
  // No I/O, so neither counted nor delayed: a count of it would measure nothing.
  fn describe(&self) -> String {
    format!("slow {}", self.inner.describe())
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.probe.call(kind::HAS, || self.inner.has(key))
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.probe.call(kind::MANIFEST, || self.inner.manifest(key))
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.probe.call(kind::FETCH, || self.inner.fetch(key, dest))
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.probe.call(kind::PUBLISH, || self.inner.publish(manifest, dir))
  }

  // Counted as a publish: it is the same kind of work, and the count of uploads stays one number.
  fn replace(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.probe.call(kind::PUBLISH, || self.inner.replace(manifest, dir))
  }

  fn claim(&self, name: &str, claim: &Claim) -> Result<Claimed, StoreError> {
    self.probe.call(kind::CLAIM, || self.inner.claim(name, claim))
  }

  fn renew(&self, name: &str, claim: &Claim) -> Result<Option<Vec<u8>>, StoreError> {
    self.probe.call(kind::RENEW, || self.inner.renew(name, claim))
  }

  fn release(&self, name: &str, owner: &str) -> Result<(), StoreError> {
    self.probe.call(kind::RELEASE, || self.inner.release(name, owner))
  }

  fn claims(&self) -> Result<Vec<(String, Claim)>, StoreError> {
    self.probe.call(kind::CLAIMS, || self.inner.claims())
  }

  fn request(&self, name: &str, request: &[u8]) -> Result<bool, StoreError> {
    self.probe.call(kind::REQUEST, || self.inner.request(name, request))
  }

  fn manifest_bytes(&self, key: &Key) -> Result<Option<Vec<u8>>, StoreError> {
    self.probe.call(kind::MANIFEST_BYTES, || self.inner.manifest_bytes(key))
  }

  fn manifests(&self, keys: &[Key]) -> Vec<Result<Option<Manifest>, StoreError>> {
    self.probe.call(kind::MANIFESTS, || self.inner.manifests(keys))
  }

  fn fetch_hashed(&self, key: &Key, manifest: &Manifest, dest: &Path, cancel: &Cancel) -> Result<bool, StoreError> {
    self.probe.call(kind::FETCH_HASHED, || {
      self.inner.fetch_hashed(key, manifest, dest, cancel)
    })
  }

  // Counted as a publish, as `replace` is: an upload is an upload, whatever the caller knew of the tier's copy.
  fn publish_absent(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self
      .probe
      .call(kind::PUBLISH, || self.inner.publish_absent(manifest, dir))
  }
}

#[cfg(test)]
mod tests;
