//! The uploader: one background thread that pushes a run's artifacts to the tier with [`Store::push_one`], so a
//! publish on the training thread never waits for a network mount.
//!
//! - Every segment, in chain order, and at the end the record and the report. A segment goes before the state it
//!   names, and the best state a pushed state names goes before that state, once.
//! - States: the pause, stop and end states, and with `tier_every = N` every N-th cadence state; no other. Two states
//!   wait: a newer state replaces a queued cadence state, a newer pause state replaces a queued pause state (it
//!   supersedes it for resuming), and a stop or end state is never dropped, so it may wait as a third or fourth.
//! - At an attempt's start, the local segments the tier lacks ([`Uploader::backlog`]) go first, in order.
//! - Every push says what the tier holds after it. `Differs` on a segment means another worker sealed that ordinal
//!   first, and on the record that another worker finished the run first: [`Uploader::superseded`] then answers, the
//!   lost record is set aside so this store reads the tier's, and nothing more is pushed. A state cannot answer
//!   `Differs` (its key holds its attempt): one that does is counted as corruption, in a warning.
//! - An I/O failure is counted, kept in a warning and tried again first, after [`RETRY_FIRST`], then twice as long
//!   after each failed try up to [`RETRY_MAX`], or at once when new work arrives: segments reach the tier in chain
//!   order, so it never holds one without those before it. A failed upload never fails a run.

mod queue;
mod worker;

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::Serialize;
use the_store::{Key, Store};

pub use queue::Counts;

use crate::event::Event;
use queue::{Queue, SEGMENTS_QUEUED, Waiting};

// Long enough that a tier which is down is not hammered, short enough that a brief outage costs little.
/// How long the uploader waits before it tries a failed push again the first time.
pub const RETRY_FIRST: Duration = Duration::from_secs(1);

/// The longest wait between two tries of a failed push; the wait doubles up to it.
pub const RETRY_MAX: Duration = Duration::from_secs(60);

/// Why a state was published, as far as the uploader cares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StateKind {
  /// The checkpoint cadence, or a request to seal: pushed only every `tier_every`-th time.
  Cadence,
  /// A pause: always pushed.
  Pause,
  /// A stop: always pushed.
  Stop,
  /// The end: always pushed.
  End,
}

/// What lost a race on the tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Lost {
  /// A segment: another worker sealed its ordinal first.
  Segment,
  /// The record: another worker finished the run first.
  Record,
}

/// Another worker published a key first: the run stops at its next slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Superseded {
  /// What lost.
  pub lost: Lost,
  /// Its key.
  pub key: Key,
  /// The output hash the tier holds.
  pub theirs: Key,
}

/// What the lifecycle and the thread share.
#[derive(Debug, Default)]
struct Shared {
  /// The queue and the thread's findings.
  queue: Mutex<Queue>,
  /// Wakes the thread on new work, and a waiter when the thread goes idle.
  wake: Condvar,
}

impl Shared {
  /// The queue, even after a thread panicked while holding it: its state is still the best account there is.
  fn lock(&self) -> MutexGuard<'_, Queue> {
    self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
  }
}

/// The uploader of one attempt: the lifecycle hands it keys and reads [`Uploader::superseded`] between slices.
#[derive(Debug)]
pub struct Uploader {
  /// The queue.
  shared: Arc<Shared>,
  /// Every `tier_every`-th cadence state is pushed; none when 0.
  tier_every: u32,
  /// The thread, joined on close.
  thread: Option<JoinHandle<()>>,
}

impl Uploader {
  /// Starts the thread that pushes to `remote`'s tier. With `tier_every = N` every N-th cadence state is pushed too;
  /// with 0, none.
  ///
  /// A store with no tier makes every push answer that there is none: nothing is uploaded and nothing fails.
  #[must_use]
  pub fn start(remote: &Store, tier_every: u32) -> Self {
    Self::start_paced(remote, tier_every, RETRY_FIRST)
  }

  /// [`start`](Self::start), a failed push tried again first after `retry_first`.
  #[must_use]
  pub(crate) fn start_paced(remote: &Store, tier_every: u32, retry_first: Duration) -> Self {
    let shared = Arc::new(Shared::default());
    let store = remote.clone();
    let worker = Arc::clone(&shared);

    let thread = std::thread::Builder::new()
      .name("the-uploader".to_owned())
      .spawn(move || worker::run(&worker, &store, retry_first));

    let thread = match thread {
      Ok(thread) => Some(thread),
      Err(error) => {
        // Without a thread nothing is pushed; the next attempt's walk hands every segment over again.
        tracing::warn!(%error, "the uploader's thread did not start; nothing is pushed this attempt");
        None
      }
    };

    Self {
      shared,
      tier_every,
      thread,
    }
  }

  /// Local segments the tier lacks, found by the chain walk at an attempt's start: pushed first, in order.
  pub fn backlog(&self, segments: &[Key]) {
    let mut queue = self.shared.lock();

    // In reverse onto the front, so they keep their order and go before anything queued already.
    for segment in segments.iter().rev() {
      queue.segments.push_front(*segment);
    }

    queue.fresh = true;
    self.shared.wake.notify_all();
  }

  /// A segment was sealed: it is pushed first, then the best state it names (once), then the state, when its kind is
  /// one that is pushed.
  pub fn segment(&self, segment: Key, state: Option<(Key, StateKind)>, best: Option<Key>) {
    let mut queue = self.shared.lock();

    if queue.superseded.is_some() {
      return;
    }

    if queue.deferring || queue.segments.len() >= SEGMENTS_QUEUED {
      if !queue.deferring {
        queue.warn(
          "deferred",
          format!("segment {segment} and later ones wait for the next attempt: the upload queue is full"),
        );
      }

      queue.deferring = true;
      queue.counts.deferred += 1;
      return;
    }

    queue.segments.push_back(segment);

    if let Some((state, kind)) = state {
      let pushed = match kind {
        StateKind::Cadence => {
          queue.cadence += 1;
          self.tier_every > 0 && queue.cadence.is_multiple_of(self.tier_every)
        }
        StateKind::Pause | StateKind::Stop | StateKind::End => true,
      };

      if pushed {
        queue.enqueue(Waiting { state, kind, best });
      } else {
        queue.counts.passed_over += 1;
      }
    }

    queue.fresh = true;
    self.shared.wake.notify_all();
  }

  /// The run finished: the record is pushed once everything before it is, then the report.
  pub fn finish(&self, record: Key, report: Option<Key>) {
    let mut queue = self.shared.lock();

    queue.finish = Some((record, report));
    queue.record_done = false;
    queue.fresh = true;
    self.shared.wake.notify_all();
  }

  /// `Some` once any push answered `Pushed::Differs` for a segment or the record: another worker published that key
  /// first.
  #[must_use]
  pub fn superseded(&self) -> Option<Superseded> {
    self.shared.lock().superseded
  }

  /// What was pushed, failed, passed over and replaced so far.
  #[must_use]
  pub fn counts(&self) -> Counts {
    self.shared.lock().counts
  }

  /// The warnings kept since the last call, as `warn` events for the run's journal.
  #[must_use]
  pub fn warnings(&self) -> Vec<Event> {
    self.shared.lock().warnings.drain(..).collect()
  }

  /// Waits up to `wait` until the thread has done all it can with what it was handed: `true` once it is idle.
  #[must_use]
  pub fn settle(&self, wait: Duration) -> bool {
    let started = Instant::now();
    let mut queue = self.shared.lock();

    while !queue.idle || queue.fresh || queue.in_flight.is_some() {
      let left = wait.saturating_sub(started.elapsed());

      if left.is_zero() || self.thread.is_none() {
        return false;
      }

      queue = match self.shared.wake.wait_timeout(queue, left) {
        Ok((queue, _)) => queue,
        Err(poisoned) => poisoned.into_inner().0,
      };
    }

    true
  }

  /// Tries once more whatever waits, stops the thread, and returns the counts.
  #[must_use]
  pub fn close(mut self) -> Counts {
    self.stop();

    self.counts()
  }

  /// Sends the stop and joins the thread, once.
  fn stop(&mut self) {
    {
      let mut queue = self.shared.lock();
      queue.closing = true;
      self.shared.wake.notify_all();
    }

    if let Some(thread) = self.thread.take()
      && thread.join().is_err()
    {
      tracing::warn!("the uploader's thread panicked");
    }
  }
}

impl Drop for Uploader {
  fn drop(&mut self) {
    self.stop();
  }
}

#[cfg(test)]
mod tests;
