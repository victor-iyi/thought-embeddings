//! Packing steps ahead of the one in use: a ring of reusable buffers and the thread that fills them in advance.
//!
//! A buffer is written only while nothing else holds it: not the step being shown, not a step queued for it, and not an
//! array a caller kept. The engine is generic over the buffer and the pack closure, so it needs no interpreter.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use the_store::Cancel;

// A training loop keeps the last step's arrays (a tensor made from them) while it packs the next, so a lone buffer
// would never be free to refill. Three let the step being read, the step being packed and one in flight to a device
// each have their own, and a loop that keeps nothing reuses the first.
/// The most buffers a ring keeps: the step shown, the steps queued for it and the one being packed fit in them.
pub const RING: usize = 3;

/// What a slot of the ring is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
  /// Free to be written once nothing outside holds its buffer.
  Free,
  /// Being written by a reservation; its buffer is out of the slot.
  Packing,
  /// Packed and waiting for the step before it to be shown.
  Queued,
  /// The one the batch shows.
  Shown,
}

/// One buffer of the ring and what it is doing.
struct Slot<B> {
  /// The buffer; `None` while a reservation holds it.
  buffer: Option<Arc<B>>,
  /// What the slot is doing.
  state: State,
}

/// Where a reservation's buffer goes when it is committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
  /// Packed ahead: held until it is shown.
  Queued,
  /// Shown from now on; the slot shown before becomes free.
  Shown,
}

/// A fixed number of reusable buffers, shared by the thread that packs and the thread that reads.
///
/// Every method takes the ring's lock for the length of a bookkeeping step only, never while a buffer is packed.
pub struct Ring<B> {
  /// The slots, at most [`RING`] unless every one is busy.
  slots: Mutex<Vec<Slot<B>>>,
}

impl<B> Default for Ring<B> {
  fn default() -> Self {
    Self {
      slots: Mutex::new(Vec::new()),
    }
  }
}

impl<B: Default> Ring<B> {
  /// An empty ring.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// The ring's slots, locked.
  fn lock(&self) -> MutexGuard<'_, Vec<Slot<B>>> {
    self.slots.lock().unwrap_or_else(PoisonError::into_inner)
  }

  /// The buffer the batch shows now, or `None` before any step was shown.
  #[must_use]
  pub fn shown(&self) -> Option<Arc<B>> {
    self
      .lock()
      .iter()
      .find(|slot| slot.state == State::Shown)
      .and_then(|slot| slot.buffer.clone())
  }

  /// Takes a buffer to write: a free one nothing else holds; else a new one while the ring has room; else a free one
  /// some holder still has, replaced; else a loose new one.
  ///
  /// A packing, queued or shown slot is never taken. The ring's lock is released before this returns, so the caller
  /// packs without holding it.
  #[must_use]
  pub fn reserve(&self) -> Reservation<'_, B> {
    let mut slots = self.lock();

    let alone = slots.iter().position(|slot| {
      slot.state == State::Free
        && slot
          .buffer
          .as_ref()
          .is_some_and(|buffer| Arc::strong_count(buffer) == 1 && Arc::weak_count(buffer) == 0)
    });

    let (at, buffer) = if let Some(at) = alone {
      (Some(at), slots[at].buffer.take().unwrap_or_default())
    } else if slots.len() < RING {
      slots.push(Slot {
        buffer: None,
        state: State::Free,
      });

      (Some(slots.len() - 1), Arc::default())
    } else if let Some(at) = slots.iter().position(|slot| slot.state == State::Free) {
      // Held outside: the holders keep their buffer, the slot gets a new one.
      slots[at].buffer = None;

      (Some(at), Arc::default())
    } else {
      (None, Arc::default())
    };

    if let Some(at) = at {
      slots[at].state = State::Packing;
    }

    Reservation {
      ring: self,
      at,
      buffer: Some(buffer),
    }
  }

  /// Makes a queued slot the one shown; the one shown before becomes free.
  pub fn show(&self, slot: usize) {
    let mut slots = self.lock();

    for (at, other) in slots.iter_mut().enumerate() {
      if at == slot {
        other.state = State::Shown;
      } else if other.state == State::Shown {
        other.state = State::Free;
      }
    }
  }

  /// Packs with `fill` into a reserved buffer and shows it, as a caller packing on its own thread does.
  ///
  /// # Errors
  ///
  /// What `fill` returns; the buffer then goes back free and what was shown stays shown.
  pub fn pack<E>(&self, fill: impl FnOnce(&mut B) -> Result<(), E>) -> Result<(), E> {
    let mut reserved = self.reserve();

    reserved.fill(fill)?;
    // Shown from now on; the slot it landed in is of no use to a caller that packs on its own thread.
    let _slot = reserved.commit(Place::Shown);

    Ok(())
  }

  /// Puts a committed buffer into its slot, and returns the slot it is in.
  fn put(&self, at: Option<usize>, buffer: Arc<B>, place: Place) -> usize {
    let mut slots = self.lock();
    let state = match place {
      Place::Queued => State::Queued,
      Place::Shown => State::Shown,
    };

    let target = at.or_else(|| {
      // No slot was free: a shown buffer is replaced (its holders keep it), else the ring grows by one.
      if place == Place::Shown {
        slots.iter().position(|slot| slot.state == State::Shown)
      } else {
        None
      }
    });

    if place == Place::Shown {
      for slot in slots.iter_mut().filter(|slot| slot.state == State::Shown) {
        slot.state = State::Free;
      }
    }

    if let Some(at) = target {
      slots[at].buffer = Some(buffer);
      slots[at].state = state;

      return at;
    }

    slots.push(Slot {
      buffer: Some(buffer),
      state,
    });

    slots.len() - 1
  }

  /// Gives a reserved slot back without a buffer written to it.
  fn release(&self, at: usize, buffer: Arc<B>) {
    let mut slots = self.lock();

    slots[at].buffer = Some(buffer);
    slots[at].state = State::Free;
  }
}

/// A buffer taken out of a [`Ring`] to be written, put back by [`Reservation::commit`] or, dropped, free.
pub struct Reservation<'ring, B: Default> {
  /// The ring it came from.
  ring: &'ring Ring<B>,
  /// Its slot, or `None` for a loose buffer.
  at: Option<usize>,
  /// The buffer, until committed.
  buffer: Option<Arc<B>>,
}

impl<B: Default> Reservation<'_, B> {
  /// Runs `fill` on the buffer, which nothing else holds.
  ///
  /// # Errors
  ///
  /// What `fill` returns.
  pub fn fill<E>(&mut self, fill: impl FnOnce(&mut B) -> Result<(), E>) -> Result<(), E> {
    let buffer = self.buffer.get_or_insert_with(Arc::default);

    if let Some(alone) = Arc::get_mut(buffer) {
      return fill(alone);
    }

    // Unreachable for a reservation the ring made, which holds the only count; a fresh buffer keeps it sound anyway.
    let mut fresh = B::default();
    fill(&mut fresh)?;
    *buffer = Arc::new(fresh);

    Ok(())
  }

  /// Puts the buffer back into the ring, queued or shown, and returns the slot it is in.
  #[must_use]
  pub fn commit(mut self, place: Place) -> Option<usize> {
    let buffer = self.buffer.take()?;

    Some(self.ring.put(self.at, buffer, place))
  }
}

impl<B: Default> Drop for Reservation<'_, B> {
  fn drop(&mut self) {
    if let (Some(at), Some(buffer)) = (self.at, self.buffer.take()) {
      self.ring.release(at, buffer);
    }
  }
}

/// What one wait on the engine gave.
#[derive(Debug, PartialEq, Eq)]
pub enum Next<E> {
  /// The next step is packed and now shown, in this slot of the ring.
  Step(usize),
  /// The next step failed to pack, with this error; no later step is packed.
  Failed(E),
  /// Nothing arrived within the wait.
  Waiting,
  /// Every step was handed over.
  Done,
  /// The thread stopped before the last step: the engine was cancelled.
  Stopped,
}

/// One step handed from the pack thread to the reader: its slot, or why it could not be packed.
type Handed<E> = Result<usize, E>;

/// The thread that packs steps `0..steps` in order into a [`Ring`], at most a few ahead of the one shown.
///
/// Dropping it fires its [`Cancel`] and joins the thread, which finishes at most the pack in progress.
pub struct Ahead<B: Default + Send + Sync + 'static, E: Send + 'static> {
  /// The ring the thread writes and the reader shows from.
  ring: Arc<Ring<B>>,
  /// Packed steps, in order; `None` once the thread is joined.
  inbox: Option<Receiver<Handed<E>>>,
  /// Fired on drop; the pack closure watches it too.
  cancel: Cancel,
  /// The thread, until joined.
  thread: Option<JoinHandle<()>>,
  /// Steps handed over so far.
  taken: usize,
  /// Steps in all.
  steps: usize,
  /// Whether an error ended the stream.
  failed: bool,
}

impl<B: Default + Send + Sync + 'static, E: Send + 'static> Ahead<B, E> {
  /// Starts the thread `the-pack-ahead`, which packs each step through `pack(step, buffer, cancel)`.
  ///
  /// `prefetch` is how many steps may be packed or queued ahead of the shown one; it is held between 1 and
  /// `RING - 1`, so the shown step, the queued ones and the one in progress always fit the ring. The thread is a plain
  /// one, never a rayon job: a `pack` that fans out uses the global pool, and nothing here waits on it.
  ///
  /// # Errors
  ///
  /// The error of starting the thread.
  pub fn start<F>(
    ring: Arc<Ring<B>>,
    steps: usize,
    prefetch: usize,
    cancel: Cancel,
    mut pack: F,
  ) -> Result<Self, std::io::Error>
  where
    F: FnMut(usize, &mut B, &Cancel) -> Result<(), E> + Send + 'static,
  {
    let (outbox, inbox) = mpsc::sync_channel(prefetch.clamp(1, RING - 1) - 1);
    let (shared, watch) = (Arc::clone(&ring), cancel.clone());

    let thread = std::thread::Builder::new()
      .name("the-pack-ahead".to_owned())
      .spawn(move || run(&shared, steps, &watch, &outbox, &mut pack))?;

    Ok(Self {
      ring,
      inbox: Some(inbox),
      cancel,
      thread: Some(thread),
      taken: 0,
      steps,
      failed: false,
    })
  }

  /// The ring the steps are packed into.
  #[must_use]
  pub fn ring(&self) -> &Arc<Ring<B>> {
    &self.ring
  }

  /// Steps in all.
  #[must_use]
  pub fn steps(&self) -> usize {
    self.steps
  }

  /// Waits up to `wait` for the next step; a step that arrives becomes the one the ring shows.
  pub fn next_within(&mut self, wait: Duration) -> Next<E> {
    if self.failed || self.taken >= self.steps {
      return Next::Done;
    }

    let Some(inbox) = &self.inbox else {
      return Next::Done;
    };

    match inbox.recv_timeout(wait) {
      Ok(Ok(slot)) => {
        self.ring.show(slot);
        self.taken += 1;

        Next::Step(slot)
      }
      Ok(Err(error)) => {
        self.failed = true;

        Next::Failed(error)
      }
      Err(RecvTimeoutError::Timeout) => Next::Waiting,
      Err(RecvTimeoutError::Disconnected) => {
        self.failed = true;

        Next::Stopped
      }
    }
  }

  /// Whether the pack thread is still running: it ends after the last step, an error, or [`close`](Self::close).
  #[must_use]
  pub fn running(&self) -> bool {
    self.thread.as_ref().is_some_and(|thread| !thread.is_finished())
  }

  /// Stops the thread and waits for it: at most one pack, already started, finishes first.
  pub fn close(&mut self) {
    self.cancel.cancel();
    // A thread blocked handing a step over wakes when the receiver is gone.
    self.inbox = None;

    if let Some(thread) = self.thread.take() {
      // A panic in the pack closure is the closure's own; the reader sees the stream end.
      let _ = thread.join();
    }
  }
}

impl<B: Default + Send + Sync + 'static, E: Send + 'static> Drop for Ahead<B, E> {
  fn drop(&mut self) {
    self.close();
  }
}

/// The pack thread's body: each step reserved, packed outside the ring's lock, queued and handed over.
fn run<B: Default, E>(
  ring: &Ring<B>,
  steps: usize,
  cancel: &Cancel,
  outbox: &SyncSender<Handed<E>>,
  pack: &mut impl FnMut(usize, &mut B, &Cancel) -> Result<(), E>,
) {
  for step in 0..steps {
    if cancel.is_cancelled() {
      return;
    }

    let mut reserved = ring.reserve();

    if let Err(error) = reserved.fill(|buffer| pack(step, buffer, cancel)) {
      drop(reserved);
      // The reader is gone only when it dropped the engine; nothing is left to tell.
      let _ = outbox.send(Err(error));

      return;
    }

    let Some(slot) = reserved.commit(Place::Queued) else {
      return;
    };

    if outbox.send(Ok(slot)).is_err() {
      return;
    }
  }
}

#[cfg(test)]
mod tests {
  use std::sync::atomic::{AtomicUsize, Ordering};
  use std::time::Instant;

  use super::*;

  /// A buffer that remembers which step wrote it.
  #[derive(Default)]
  struct Page {
    /// The step written, or `None` before any.
    step: Option<usize>,
  }

  /// The longest a test waits for a step.
  const PATIENCE: Duration = Duration::from_secs(20);

  /// Waits for the next step, panicking past [`PATIENCE`].
  fn take<B: Default + Send + Sync + 'static, E: Send + std::fmt::Debug + 'static>(ahead: &mut Ahead<B, E>) -> Next<E> {
    let started = Instant::now();

    loop {
      match ahead.next_within(Duration::from_millis(10)) {
        Next::Waiting if started.elapsed() < PATIENCE => {}
        other => return other,
      }
    }
  }

  #[test]
  fn steps_arrive_in_order_with_at_most_prefetch_ahead() {
    for prefetch in [1_usize, 2] {
      let started = Arc::new(AtomicUsize::new(0));
      let seen = Arc::clone(&started);
      let ring = Arc::new(Ring::<Page>::new());

      let mut ahead = Ahead::<Page, ()>::start(Arc::clone(&ring), 12, prefetch, Cancel::new(), move |step, page, _| {
        seen.fetch_add(1, Ordering::SeqCst);
        page.step = Some(step);

        Ok(())
      })
      .expect("the thread starts");

      for step in 0..12 {
        assert!(matches!(take(&mut ahead), Next::Step(_)), "step {step} arrives");

        let shown = ring.shown().expect("a step is shown");
        assert_eq!(shown.step, Some(step), "steps arrive in order");

        // Let the thread run as far ahead as it may before counting.
        std::thread::sleep(Duration::from_millis(15));
        assert!(
          started.load(Ordering::SeqCst) <= step + 1 + prefetch,
          "prefetch {prefetch}: at step {step} {} were started",
          started.load(Ordering::SeqCst)
        );
      }

      assert_eq!(take(&mut ahead), Next::Done);
    }
  }

  #[test]
  fn a_held_slot_is_never_written() {
    let ring = Arc::new(Ring::<Page>::new());

    let mut ahead = Ahead::<Page, ()>::start(Arc::clone(&ring), 20, 2, Cancel::new(), |step, page, _| {
      page.step = Some(step);

      Ok(())
    })
    .expect("the thread starts");

    // Every shown buffer is kept, as a caller keeping its arrays does; a held one is replaced, not refilled.
    let mut held = Vec::new();

    for step in 0..20 {
      assert!(matches!(take(&mut ahead), Next::Step(_)));
      held.push((step, ring.shown().expect("a step is shown")));

      std::thread::sleep(Duration::from_millis(2));

      for (expected, page) in &held {
        assert_eq!(page.step, Some(*expected), "a held buffer keeps what its step wrote");
      }
    }

    // A caller packing on its own thread skips the buffers held and the ones queued.
    ring
      .pack::<()>(|page| {
        page.step = Some(99);

        Ok(())
      })
      .expect("the manual pack works");

    for (expected, page) in &held {
      assert_eq!(page.step, Some(*expected));
    }
  }

  #[test]
  fn a_pack_error_arrives_at_its_step() {
    let ring = Arc::new(Ring::<Page>::new());

    let mut ahead = Ahead::<Page, String>::start(Arc::clone(&ring), 6, 2, Cancel::new(), |step, page, _| {
      if step == 3 {
        return Err(format!("step {step} cannot be packed"));
      }

      page.step = Some(step);

      Ok(())
    })
    .expect("the thread starts");

    for step in 0..3 {
      assert!(matches!(take(&mut ahead), Next::Step(_)), "step {step} arrives");
    }

    assert_eq!(take(&mut ahead), Next::Failed("step 3 cannot be packed".to_owned()));
    assert_eq!(take(&mut ahead), Next::Done, "nothing follows the failed step");
  }

  #[test]
  fn dropping_the_engine_stops_and_joins_its_thread() {
    let entered = Arc::new(AtomicUsize::new(0));
    let finished = Arc::new(AtomicUsize::new(0));
    let (enter, finish) = (Arc::clone(&entered), Arc::clone(&finished));
    let ring = Arc::new(Ring::<Page>::new());

    let mut ahead = Ahead::<Page, ()>::start(ring, 1_000, 1, Cancel::new(), move |step, page, cancel| {
      enter.fetch_add(1, Ordering::SeqCst);

      // A pack that only ends when the engine is cancelled, as a long one polling its token would.
      while step > 0 && !cancel.is_cancelled() {
        std::thread::sleep(Duration::from_millis(1));
      }

      page.step = Some(step);
      finish.fetch_add(1, Ordering::SeqCst);

      Ok(())
    })
    .expect("the thread starts");

    // Step 0 is handed over, so the thread goes on into step 1, which only the drop ends.
    assert!(matches!(take(&mut ahead), Next::Step(_)));

    let started = Instant::now();

    while entered.load(Ordering::SeqCst) < 2 && started.elapsed() < PATIENCE {
      std::thread::sleep(Duration::from_millis(1));
    }

    drop(ahead);

    // Joined: nothing runs after the drop, and at most the pack that was in progress finished.
    let (entered_then, finished_then) = (entered.load(Ordering::SeqCst), finished.load(Ordering::SeqCst));
    std::thread::sleep(Duration::from_millis(30));

    assert_eq!(
      entered.load(Ordering::SeqCst),
      entered_then,
      "no pack starts after the drop"
    );
    assert_eq!(
      finished.load(Ordering::SeqCst),
      finished_then,
      "no pack ends after the drop"
    );
    assert!(
      entered_then <= 3,
      "the thread was stopped, not run through ({entered_then} packs entered)"
    );
  }

  #[test]
  fn the_pack_thread_is_not_a_rayon_worker() {
    let ring = Arc::new(Ring::<Page>::new());
    let on_a_worker = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&on_a_worker);

    let mut ahead = Ahead::<Page, ()>::start(ring, 4, 1, Cancel::new(), move |step, page, _| {
      if rayon::current_thread_index().is_some() {
        seen.fetch_add(1, Ordering::SeqCst);
      }

      page.step = Some(step);

      Ok(())
    })
    .expect("the thread starts");

    for _ in 0..4 {
      assert!(matches!(take(&mut ahead), Next::Step(_)));
    }

    assert_eq!(
      on_a_worker.load(Ordering::SeqCst),
      0,
      "the pack closure never ran on a rayon worker"
    );
  }
}
