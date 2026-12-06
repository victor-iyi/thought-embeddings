//! The in-process wake: a writer in this process bumps a counter of the run it wrote to, and a waiter of the same
//! process wakes at once instead of at its next timed read. Another process's writes are still seen at that read.
//!
//! The registry holds counters, never lines: a woken waiter reads what is new itself. It is keyed by the run's key, so
//! two stores of one process that share a run only wake each other's waiters for nothing.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use the_store::wait::{Condition, Watch, lock};
use the_store::{Cancel, Key};

/// What was written: one counter each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Signal {
  /// Lines reached the journal's files, or a stretch was rotated, or the writer stopped.
  Journal,
  /// A request was written to `control.json`.
  Control,
  /// `status.json` was written.
  Status,
}

impl Signal {
  /// The counter's place.
  const fn index(self) -> usize {
    match self {
      Self::Journal => 0,
      Self::Control => 1,
      Self::Status => 2,
    }
  }
}

/// One run's counters and the condition its waiters wait on.
#[derive(Debug, Default)]
pub(crate) struct Wake {
  /// How often each signal was given.
  counts: Mutex<[u64; 3]>,
  /// Notified after every count and on a cancel.
  changed: Condvar,
}

/// The live wakes of runs, by key.
#[derive(Debug, Default)]
pub(crate) struct Registry {
  /// One entry per run with a live writer or waiter; dead entries go at the next insert.
  map: Mutex<BTreeMap<Key, Weak<Wake>>>,
}

/// The process's registry.
static REGISTRY: Registry = Registry::new();

/// The wake of `run`, made on first use; it lives while a handle does.
pub(crate) fn wake(run: &Key) -> Arc<Wake> {
  REGISTRY.wake(run)
}

/// Tells the waiters of `run` that `signal` happened; nothing when no wake of `run` is live.
pub(crate) fn notify(run: &Key, signal: Signal) {
  REGISTRY.notify(run, signal);
}

impl Registry {
  /// An empty registry.
  pub(crate) const fn new() -> Self {
    Self {
      map: Mutex::new(BTreeMap::new()),
    }
  }

  /// The wake of `run`, made on first use.
  pub(crate) fn wake(&self, run: &Key) -> Arc<Wake> {
    let mut map = lock(&self.map);

    if let Some(wake) = map.get(run).and_then(Weak::upgrade) {
      return wake;
    }

    map.retain(|_, wake| wake.strong_count() > 0);

    let wake = Arc::new(Wake::default());
    map.insert(*run, Arc::downgrade(&wake));

    wake
  }

  /// Counts `signal` on `run`'s wake, if one is live, and wakes its waiters.
  pub(crate) fn notify(&self, run: &Key, signal: Signal) {
    // The map's lock is let go before the wake's is taken: the two are never held together.
    let wake = lock(&self.map).get(run).and_then(Weak::upgrade);

    if let Some(wake) = wake {
      wake.bump(signal);
    }
  }

  /// The entries held, dead ones included.
  #[cfg(test)]
  pub(crate) fn entries(&self) -> usize {
    lock(&self.map).len()
  }

  /// The entries whose wake is live.
  #[cfg(test)]
  pub(crate) fn live(&self) -> usize {
    lock(&self.map).values().filter(|wake| wake.strong_count() > 0).count()
  }
}

impl Wake {
  /// How often `signal` was given so far: read it before looking, and wait while it is unchanged.
  pub(crate) fn seen(&self, signal: Signal) -> u64 {
    lock(&self.counts)[signal.index()]
  }

  /// Waits until `signal`'s counter moves past `seen`, `cancel` is set or `limit` passes; returns the counter.
  ///
  /// # Panics
  ///
  /// In debug builds, on an async runtime thread: it blocks.
  pub(crate) fn wait(self: &Arc<Self>, signal: Signal, seen: u64, limit: Duration, cancel: &Cancel) -> u64 {
    debug_assert!(
      !the_store::io::on_runtime(),
      "a run's wake blocks, and this is an async runtime thread"
    );

    // A limit too far to name is no limit.
    let deadline = Instant::now().checked_add(limit);

    // Made with no lock held: a cancel firing now takes this wake's lock to notify.
    let watch = Watch::new(self, cancel);
    let counts = watch.wait_while(&self.changed, lock(&self.counts), deadline, |counts| {
      counts[signal.index()] == seen
    });

    let now = counts[signal.index()];
    drop(counts);
    drop(watch);

    now
  }

  /// Counts `signal` and wakes every waiter, after the lock is let go.
  fn bump(&self, signal: Signal) {
    {
      let mut counts = lock(&self.counts);
      counts[signal.index()] = counts[signal.index()].wrapping_add(1);
    }

    self.changed.notify_all();
  }
}

// A cancel notifies the same condition variable a bump does.
impl Condition for Wake {
  type State = [u64; 3];

  fn state(&self) -> &Mutex<[u64; 3]> {
    &self.counts
  }

  fn changed(&self) -> &Condvar {
    &self.changed
  }
}

#[cfg(test)]
mod tests;
