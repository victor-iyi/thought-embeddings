//! The background publisher: a bounded queue of uploads to the remote tier, run by a few plain threads, and the flush
//! that waits for them.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use super::transfer::TierCopy;
use super::{Artifact, Store};
use crate::cancel::Cancel;
use crate::error::{StoreError, WithCauses};
use crate::key::Key;
use crate::manifest::Manifest;
use crate::tier::Tier;
use crate::wait::{Condition, Watch, lock};

/// How many uploads may wait and how many run at once in a store's background publisher.
///
/// # Examples
///
/// ```
/// use the_store::Publisher;
///
/// let publisher = Publisher::default();
/// assert_eq!((publisher.queued, publisher.in_flight), (Publisher::QUEUED, Publisher::IN_FLIGHT));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Publisher {
  /// Uploads that may wait in the queue; a caller that finds it full waits for room. 0 counts as 1.
  pub queued: usize,
  /// Uploads that run at once, each on a worker thread of its own. 0 counts as 1.
  pub in_flight: usize,
}

impl Publisher {
  /// Uploads that may wait in the queue by default.
  pub const QUEUED: usize = 64;
  /// Uploads that run at once by default: the publisher's own bound, outside the-io's lanes and `LONG_CALLS`.
  pub const IN_FLIGHT: usize = 4;
}

impl Default for Publisher {
  /// [`Publisher::QUEUED`] waiting, [`Publisher::IN_FLIGHT`] at once.
  fn default() -> Self {
    Self {
      queued: Self::QUEUED,
      in_flight: Self::IN_FLIGHT,
    }
  }
}

/// What a flush waited for.
///
/// # Examples
///
/// ```
/// use the_store::{Cancel, Flushed, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
///
/// // No publisher: nothing was queued, so nothing is waited for.
/// assert_eq!(store.flush_uploads(&Cancel::new())?, Flushed::default());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Flushed {
  /// Uploads queued since the previous flush, every one finished now.
  pub uploads: usize,
}

// Enough to say what went wrong with the first few; past it only the ticket and the key are kept, so a tier that
// fails every upload of a long run costs a few bytes per upload, not a whole error each.
/// Failed uploads whose full error is kept until a flush reports them: the lowest tickets.
const KEPT_FAILURES: usize = 64;

/// A store's handle on its publisher, shared by its clones; dropping the last one closes the queue.
pub(super) struct Uploads {
  /// What the workers share with the handle.
  shared: Arc<Shared>,
}

/// The publisher's state and the three conditions its threads wait on.
struct Shared {
  /// Uploads that may wait, at least 1.
  queued: usize,
  /// Worker threads at most, at least 1.
  in_flight: usize,
  /// The queue, the tickets and the failures.
  state: Mutex<State>,
  /// A job was queued, or the queue closed: for workers.
  work: Condvar,
  /// A job left the queue: for callers waiting for room.
  room: Condvar,
  /// An upload finished, or a flush's cancel fired: for flushes.
  done: Condvar,
  /// Whether a failed thread start has been logged, so it is logged once.
  warned: AtomicBool,
}

/// What the publisher's mutex guards.
#[derive(Default)]
struct State {
  /// Uploads not yet taken by a worker, in ticket order.
  jobs: VecDeque<Job>,
  /// The ticket the next queued upload gets.
  next: u64,
  /// Tickets queued and not finished: waiting or running.
  unfinished: BTreeSet<u64>,
  /// Worker threads started.
  workers: usize,
  /// Set when the last handle dropped: workers finish the queue, then exit.
  closed: bool,
  /// Every unreported failure's key, by ticket.
  failed: BTreeMap<u64, Key>,
  /// The full errors of the lowest [`KEPT_FAILURES`] unreported failures, by ticket.
  errors: BTreeMap<u64, StoreError>,
  /// The highest target of a flush that finished its wait.
  flushed: u64,
  /// Flushes in their wait.
  flushing: usize,
}

/// One queued upload: only what the upload needs.
struct Job {
  /// Its place in the queue's order.
  ticket: u64,
  /// The tier attached when it was queued.
  tier: Arc<dyn Tier>,
  /// The artifact's manifest.
  manifest: Manifest,
  /// Where the artifact's files are.
  dir: PathBuf,
  /// What the upload does with the tier's copy, as the commit decided.
  copy: TierCopy,
}

impl Job {
  /// Uploads the artifact with the same tier call the write-through makes; a failure is logged and returned.
  ///
  /// # Errors
  ///
  /// The tier's.
  fn upload(&self) -> Result<(), StoreError> {
    let published = match self.copy {
      TierCopy::Keep => self.tier.publish(&self.manifest, &self.dir),
      TierCopy::Replace => self.tier.replace(&self.manifest, &self.dir),
      TierCopy::Absent => self.tier.publish_absent(&self.manifest, &self.dir),
    };

    if let Err(error) = &published {
      // The local copy is complete and verified; a failed upload is retried by `the store push`.
      tracing::warn!(key = %self.manifest.key, error = %WithCauses(&error), "publishing to the remote tier failed");
    }

    published
  }
}

// A flush is the one wait a cancel ends: its condition variable is `done`.
impl Condition for Shared {
  type State = State;

  fn state(&self) -> &Mutex<State> {
    &self.state
  }

  fn changed(&self) -> &Condvar {
    &self.done
  }
}

impl Shared {
  /// Waits on `condvar` with `state`, taking a poisoned lock as it is: no user code runs under it.
  fn wait<'a>(condvar: &Condvar, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
    condvar.wait(state).unwrap_or_else(PoisonError::into_inner)
  }

  /// The front job, waiting while the queue is empty and open; `None` once it is closed and empty.
  fn next_job(&self) -> Option<Job> {
    let mut state = lock(&self.state);

    loop {
      if let Some(job) = state.jobs.pop_front() {
        drop(state);
        self.room.notify_one();

        return Some(job);
      }

      if state.closed {
        return None;
      }

      state = Self::wait(&self.work, state);
    }
  }

  /// The front job if there is one, without waiting.
  fn try_job(&self) -> Option<Job> {
    let job = lock(&self.state).jobs.pop_front();

    if job.is_some() {
      self.room.notify_one();
    }

    job
  }

  /// Runs `job`'s upload outside the lock, then marks its ticket finished and keeps its failure for a flush.
  fn run(&self, job: &Job) {
    let result = job.upload();
    let mut state = lock(&self.state);

    state.unfinished.remove(&job.ticket);

    if let Err(error) = result {
      state.failed.insert(job.ticket, job.manifest.key);
      state.errors.insert(job.ticket, error);

      // Only the lowest tickets keep their error; the ticket and the key stay, so the count is exact.
      if state.errors.len() > KEPT_FAILURES {
        state.errors.pop_last();
      }
    }

    drop(state);
    self.done.notify_all();
  }

  /// A worker's life: uploads until the queue is closed and empty.
  fn work(&self) {
    while let Some(job) = self.next_job() {
      self.run(&job);
    }
  }

  /// Waits until every upload queued before the call has finished, or the watched cancel fires, then takes the
  /// failures among them.
  ///
  /// # Errors
  ///
  /// As [`Store::flush_uploads`].
  fn wait_and_take(&self, watch: &Watch<'_>) -> Result<Flushed, StoreError> {
    let mut state = lock(&self.state);
    let target = state.next;
    let pending = |state: &State| state.unfinished.first().is_some_and(|&ticket| ticket < target);

    state.flushing += 1;

    let mut state = watch.wait_while(&self.done, state, None, |state| pending(state));

    state.flushing -= 1;

    // Cancelled first: the flush ends, the uploads go on, and the next flush counts them.
    if pending(&state) {
      return Err(StoreError::Cancelled);
    }

    let uploads = usize::try_from(target.saturating_sub(state.flushed)).unwrap_or(usize::MAX);
    state.flushed = state.flushed.max(target);

    let later = state.failed.split_off(&target);
    let failed = std::mem::replace(&mut state.failed, later);
    let later = state.errors.split_off(&target);
    let mut errors = std::mem::replace(&mut state.errors, later);
    drop(state);

    let Some((ticket, key)) = failed.first_key_value() else {
      return Ok(Flushed { uploads });
    };

    let source = errors.remove(ticket).unwrap_or_else(|| StoreError::Io {
      path: PathBuf::from(key.to_string()),
      source: std::io::Error::other(format!(
        "its error was not kept: more than {KEPT_FAILURES} uploads failed first"
      )),
    });

    Err(StoreError::Publisher {
      key: *key,
      failed: failed.len(),
      source: Box::new(source),
    })
  }
}

impl Uploads {
  /// An open queue with no worker yet: the first queued upload starts one.
  fn new(publisher: Publisher) -> Self {
    Self {
      shared: Arc::new(Shared {
        queued: publisher.queued.max(1),
        in_flight: publisher.in_flight.max(1),
        state: Mutex::default(),
        work: Condvar::new(),
        room: Condvar::new(),
        done: Condvar::new(),
        warned: AtomicBool::new(false),
      }),
    }
  }

  /// Queues an upload of `artifact` to `tier`, waiting while the queue is full; starts a worker while fewer than the
  /// bound run.
  fn queue(&self, tier: Arc<dyn Tier>, artifact: &Artifact, copy: TierCopy) {
    let shared = &self.shared;
    let mut state = lock(&shared.state);

    while state.jobs.len() >= shared.queued {
      state = Shared::wait(&shared.room, state);
    }

    let ticket = state.next;
    state.next += 1;
    state.unfinished.insert(ticket);

    state.jobs.push_back(Job {
      ticket,
      tier,
      manifest: artifact.manifest.clone(),
      dir: artifact.dir.clone(),
      copy,
    });

    let start = (state.workers < shared.in_flight).then(|| {
      state.workers += 1;
      state.workers - 1
    });

    drop(state);
    shared.work.notify_one();

    if let Some(index) = start {
      self.start_worker(index);
    }
  }

  /// Starts worker `index`; if the thread cannot start, uploads one queued artifact on the caller's thread, so the
  /// queue still moves.
  fn start_worker(&self, index: usize) {
    let shared = Arc::clone(&self.shared);
    let started = std::thread::Builder::new()
      .name(format!("the-store publish {index}"))
      .spawn(move || shared.work());

    let Err(error) = started else { return };

    if !self.shared.warned.swap(true, Ordering::Relaxed) {
      let error = WithCauses(&error);

      tracing::warn!(%error, "a publisher thread could not start; uploading on the caller's thread");
    }

    lock(&self.shared.state).workers -= 1;

    if let Some(job) = self.shared.try_job() {
      self.shared.run(&job);
    }
  }

  /// Waits for every upload queued before the call; see [`Store::flush_uploads`].
  ///
  /// # Errors
  ///
  /// As [`Store::flush_uploads`].
  fn flush(&self, cancel: &Cancel) -> Result<Flushed, StoreError> {
    if cancel.is_cancelled() {
      return Err(StoreError::Cancelled);
    }

    // Made before the publisher's lock is taken, since a fired cancel takes it; dropped with no lock of ours held,
    // since dropping takes the cancel's own.
    let watch = Watch::new(&self.shared, cancel);
    let flushed = self.shared.wait_and_take(&watch);
    drop(watch);

    flushed
  }
}

impl Drop for Uploads {
  fn drop(&mut self) {
    lock(&self.shared.state).closed = true;
    self.shared.work.notify_all();
  }
}

impl Store {
  /// The same store, uploading new artifacts in the background: `get_or_create` returns once the upload is queued.
  ///
  /// A full queue makes the caller wait for room; nothing is dropped. Uploads run on at most
  /// [`Publisher::in_flight`] plain threads of their own, started by the first queued upload. When the last clone
  /// holding the publisher drops, the queued uploads still finish. A failure is logged at once and reported by
  /// [`Store::flush_uploads`]; `the store push` repairs a process that exited before it flushed. Without a remote
  /// tier nothing is ever queued. [`Store::without_tier`] drops the publisher. Replaces any publisher attached
  /// before.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Cancel, Determinism, DirTier, Producer, Publisher, Recipe, Store, Tier};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  /// let store = Store::open(root.path())?
  ///   .with_remote(DirTier::open(drive.path())?)
  ///   .with_publisher(Publisher::default());
  /// let recipe = Recipe::new("demo.queued", Producer::built_in("doc-example", "1"));
  ///
  /// store.get_or_create(&recipe, Determinism::Recipe, |dir| Ok(std::fs::write(dir.join("x"), "x")?))?;
  ///
  /// // Once the flush returns, every upload queued before it is on the tier.
  /// assert_eq!(store.flush_uploads(&Cancel::new())?.uploads, 1);
  /// assert!(DirTier::open(drive.path())?.has(&recipe.key())?);
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn with_publisher(mut self, publisher: Publisher) -> Self {
    self.publisher = Some(Arc::new(Uploads::new(publisher)));
    self
  }

  /// Waits for every upload queued before this call; `Ok` with nothing to wait for when no publisher is attached.
  ///
  /// Uploads queued after the call starts are not waited for, and their failures are left for a later flush.
  /// [`Flushed::uploads`] counts the uploads queued since the previous flush that finished its wait.
  ///
  /// # Errors
  ///
  /// [`StoreError::Publisher`] for the lowest-ticket upload queued before this call that failed and was not reported
  /// yet (the local copy is complete; `the store push` retries it), and [`StoreError::Cancelled`] if `cancel` has
  /// fired or fires first. A cancelled flush leaves every queued upload running; a `cancel` that has already fired
  /// returns at once, without waiting.
  ///
  /// # Panics
  ///
  /// In debug builds, on an async runtime thread: the flush blocks.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Cancel, Determinism, DirTier, Producer, Publisher, Recipe, Store, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  /// let store = Store::open(root.path())?
  ///   .with_remote(DirTier::open(drive.path())?)
  ///   .with_publisher(Publisher { queued: 8, in_flight: 2 });
  ///
  /// for n in 0..3 {
  ///   let recipe = Recipe::new("demo.flushed", Producer::built_in("doc-example", "1")).params(&n)?;
  ///   store.get_or_create(&recipe, Determinism::Recipe, |dir| Ok(std::fs::write(dir.join("n"), n.to_string())?))?;
  /// }
  ///
  /// assert_eq!(store.flush_uploads(&Cancel::new())?.uploads, 3);
  /// assert_eq!(store.flush_uploads(&Cancel::new())?.uploads, 0, "nothing queued since");
  ///
  /// // A cancel that has already fired returns at once.
  /// let fired = Cancel::new();
  /// fired.cancel();
  /// assert!(matches!(store.flush_uploads(&fired), Err(StoreError::Cancelled)));
  /// # Ok(())
  /// # }
  /// ```
  pub fn flush_uploads(&self, cancel: &Cancel) -> Result<Flushed, StoreError> {
    crate::io::assert_off_runtime("Store::flush_uploads");

    match &self.publisher {
      Some(uploads) => uploads.flush(cancel),
      None => Ok(Flushed::default()),
    }
  }

  /// Whether a commit leaves its upload to the background publisher: one is attached and there is a tier to upload to.
  pub(super) fn publishes_later(&self) -> bool {
    self.publisher.is_some() && self.remote.is_some()
  }

  /// Queues the upload of `artifact`, just committed, to the background publisher; waits while its queue is full.
  ///
  /// Called only once `apart` has returned and the key's lock is dropped, so a caller waiting for room holds neither.
  pub(super) fn queue_upload(&self, artifact: &Artifact, copy: TierCopy) {
    if let (Some(uploads), Some(remote)) = (&self.publisher, &self.remote) {
      uploads.queue(Arc::clone(remote), artifact, copy);
    }
  }
}

#[cfg(test)]
mod tests;
