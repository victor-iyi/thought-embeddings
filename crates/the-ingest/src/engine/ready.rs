//! Which source files are in place: what a fetch tells a build that runs beside it.
//!
//! The fetch marks each file once it is renamed into place and its fingerprint recorded, then closes the set (every
//! file is in place) or abandons it (the fetch failed or stopped). The build waits on it between starting units.

use std::collections::BTreeSet;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use the_adapter::IngestError;
use the_store::Cancel;
use the_store::wait::{Condition, Watch, lock};

/// The name a refused wait gives: the form that runs the wait on a plain thread of its own.
pub(crate) const PLAIN_THREAD_FORM: &str = "the_ingest::fetch_and_build";

/// What a [`Ready`] knows, under its lock.
#[derive(Debug, Default)]
struct State {
  /// The files marked so far, relative to the source folder.
  marked: BTreeSet<String>,
  /// Every file is in place.
  closed: bool,
  /// The fetch failed or stopped: no unit not yet started may start.
  abandoned: bool,
  /// Bumped by every change and every poke, so a waiter knows something happened since it last looked.
  generation: u64,
  /// Bumped by every mark, close and abandon, never by a poke: what can change the units a discovery finds.
  changes: u64,
}

/// The lock and the condition variable a [`Ready`] and the wakers of its waiters share.
#[derive(Debug, Default)]
struct Shared {
  /// The state.
  state: Mutex<State>,
  /// Notified on every bump of the generation, and by a cancel.
  changed: Condvar,
}

impl Shared {
  /// The state, also after a panic elsewhere (every update leaves it whole).
  fn lock(&self) -> MutexGuard<'_, State> {
    lock(&self.state)
  }

  /// Applies `change` under the lock, bumps the generation and wakes every waiter.
  fn bump(&self, change: impl FnOnce(&mut State)) {
    let mut state = self.lock();
    change(&mut state);
    state.generation += 1;
    drop(state);

    self.changed.notify_all();
  }
}

// A cancel notifies the same condition variable a bump does.
impl Condition for Shared {
  type State = State;

  fn state(&self) -> &Mutex<State> {
    &self.state
  }

  fn changed(&self) -> &Condvar {
    &self.changed
  }
}

/// The source files of a build that are in place, shared (as `Arc<Ready>`) by the fetch that marks them and the
/// build that waits for them.
///
/// Marking, closing and abandoning take one short lock and wake the waiters; none of them waits on anything else,
/// so the fetch's runtime threads call them freely.
///
/// # Examples
///
/// ```
/// use the_ingest::Ready;
///
/// let ready = Ready::new();
/// ready.mark("S1.csv");
/// assert!(ready.is_marked("S1.csv") && !ready.is_marked("S2.csv"));
///
/// // Once closed, every file counts as in place.
/// ready.close();
/// assert!(ready.is_closed() && ready.is_marked("S2.csv"));
///
/// // A build of files already in place starts closed.
/// assert!(Ready::all().is_closed());
/// ```
#[derive(Debug, Default)]
pub struct Ready {
  /// What the fetch and the build share.
  shared: Arc<Shared>,
}

impl Ready {
  /// Nothing marked, open.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Closed from the start: every file counts as marked.
  #[must_use]
  pub fn all() -> Self {
    let ready = Self::new();
    ready.shared.lock().closed = true;

    ready
  }

  /// Marks `path` (relative to the source folder) as in place.
  pub fn mark(&self, path: &str) {
    self.shared.bump(|state| {
      state.marked.insert(path.to_owned());
      state.changes += 1;
    });
  }

  /// Says the fetch finished: every file is in place.
  pub fn close(&self) {
    self.shared.bump(|state| {
      state.closed = true;
      state.changes += 1;
    });
  }

  /// Says the fetch failed or stopped: no unit not yet started may start.
  pub fn abandon(&self) {
    self.shared.bump(|state| {
      state.abandoned = true;
      state.changes += 1;
    });
  }

  /// Whether `path` is in place: marked, or the set is closed.
  #[must_use]
  pub fn is_marked(&self, path: &str) -> bool {
    let state = self.shared.lock();

    state.closed || state.marked.contains(path)
  }

  /// Whether every file is in place.
  #[must_use]
  pub fn is_closed(&self) -> bool {
    self.shared.lock().closed
  }

  /// Whether the fetch failed or stopped.
  pub(crate) fn is_abandoned(&self) -> bool {
    self.shared.lock().abandoned
  }

  /// The generation now: a later [`Ready::wait`] given it returns once anything changes.
  pub(crate) fn generation(&self) -> u64 {
    self.shared.lock().generation
  }

  /// How many marks, closes and abandons there were so far: a discovery made after this count was read sees every
  /// file they named.
  pub(crate) fn changes(&self) -> u64 {
    self.shared.lock().changes
  }

  /// Wakes the waiter without changing anything: a unit finished, so another may start.
  pub(crate) fn poke(&self) {
    self.shared.bump(|_| {});
  }

  /// Blocks this thread until the generation passes `seen` (a mark, a close, an abandon, a poke) or `cancel` fires;
  /// returns the generation then.
  ///
  /// A cancel wakes it at once: its waker notifies the same condition variable.
  ///
  /// # Errors
  ///
  /// [`IngestError::Cancelled`] once `cancel` fires; [`IngestError::WrongThread`] on a rayon worker or a thread of
  /// the async runtime, which must never wait on a fetch.
  pub(crate) fn wait(&self, seen: u64, cancel: &Cancel) -> Result<u64, IngestError> {
    refuse_waiting_here()?;

    // Made with no lock held: a cancel firing now takes the lock to notify.
    let watch = Watch::new(&self.shared, cancel);
    let state = watch.wait_while(&self.shared.changed, self.shared.lock(), None, |state| {
      state.generation <= seen
    });

    let generation = state.generation;
    drop(state);

    if watch.is_cancelled() {
      return Err(IngestError::Cancelled);
    }

    Ok(generation)
  }
}

/// Refuses a wait on a rayon worker or a thread of the async runtime, in every build.
///
/// # Errors
///
/// [`IngestError::WrongThread`] naming [`PLAIN_THREAD_FORM`].
pub(crate) fn refuse_waiting_here() -> Result<(), IngestError> {
  if rayon::current_thread_index().is_some() || the_store::io::on_runtime() {
    return Err(IngestError::WrongThread {
      use_instead: PLAIN_THREAD_FORM,
    });
  }

  Ok(())
}

#[cfg(test)]
mod tests;
