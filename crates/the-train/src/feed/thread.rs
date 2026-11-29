//! Where the feed's device uploads run: on a step thread, the thread that owns the device stream they are first read
//! on, never on a feed's worker or a job of its pool. Debug builds panic on a breach.
//!
//! # Examples
//!
//! [`Feed::start`](super::Feed::start) takes the calling thread as its step thread; the tests in
//! `feed::tests::thread` show each breach caught.

use std::cell::Cell;
use std::thread::ThreadId;

thread_local! {
  /// Set while the calling thread runs a feed's worker loop or a job the feed handed to its pool.
  ///
  /// # Examples
  ///
  /// [`feed_side`] sets it for the length of its work; the test `an_arena_leased_on_the_feeds_side_is_caught` in
  /// `feed::tests::thread` shows a lease made while it is set refused.
  static FEED_SIDE: Cell<bool> = const { Cell::new(false) };
}

/// Runs `work` marked as the feed's side: the worker loop or a job of the feed's pool, where no upload may run.
///
/// The mark is the calling thread's for the length of `work` and is put back as it was after it, on unwind too, so a
/// pool job run inline on a step thread leaves that thread a step thread.
///
/// # Examples
///
/// The test `an_arena_leased_on_the_feeds_side_is_caught` in `feed::tests::thread` shows a lease made inside it
/// refused; every feed job and its worker loop runs inside it.
pub(crate) fn feed_side<T>(work: impl FnOnce() -> T) -> T {
  /// Puts the mark back as it was when dropped.
  ///
  /// # Examples
  ///
  /// [`feed_side`] holds one for the length of its work.
  struct Restore(bool);

  impl Drop for Restore {
    fn drop(&mut self) {
      FEED_SIDE.with(|side| side.set(self.0));
    }
  }

  let _restore = Restore(FEED_SIDE.with(|side| side.replace(true)));

  work()
}

/// Whether the calling thread is running the feed's side: inside [`feed_side`].
///
/// # Examples
///
/// [`StepThread::current`] and [`StepThread::check`] read it; the test `an_arena_leased_on_the_feeds_side_is_caught`
/// in `feed::tests::thread` shows it set.
fn on_feed_side() -> bool {
  FEED_SIDE.with(Cell::get)
}

/// The thread a feed's uploads run on: the one that started the feed, which runs its steps; or, for an arena, the one
/// that builds it (a run's step thread, the first to lease it when it is shared).
///
/// A backend queues an upload on the stream of the thread that makes it. Made on any other thread, the copy lands on a
/// second stream, and the step's kernels on the first must wait for it across streams. So the feed's worker and its
/// pool make host bytes only, and this thread moves them into tensors.
///
/// # Examples
///
/// The tests in `feed::tests::thread` show each breach caught; [`Feed::start`](super::Feed::start) takes the calling
/// thread as its step thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepThread(ThreadId);

impl StepThread {
  /// The calling thread, as the step thread of the feed it starts or of the arena it builds.
  ///
  /// # Panics
  ///
  /// In debug builds, on the feed's side (its worker loop or a job of its pool): no step and no upload runs there.
  ///
  /// # Examples
  ///
  /// The test `an_arena_leased_on_the_feeds_side_is_caught` in `feed::tests::thread` shows the panic.
  #[track_caller]
  pub(crate) fn current() -> Self {
    debug_assert!(
      !on_feed_side(),
      "a step thread was taken on a feed's worker or a job of its pool: uploads run on the thread that owns the \
       device stream they are read on, never there"
    );

    Self(std::thread::current().id())
  }

  /// Panics in debug builds unless the calling thread is this one, off the feed's side: `what` uploads.
  ///
  /// # Examples
  ///
  /// The tests `a_step_uploaded_off_the_step_thread_is_caught` and `an_arena_uploaded_on_a_pool_job_is_caught` in
  /// `feed::tests::thread` show the panic.
  #[track_caller]
  pub(crate) fn check(self, what: &'static str) {
    debug_assert!(
      std::thread::current().id() == self.0 && !on_feed_side(),
      "`{what}` uploads to the device off its step thread: an upload runs on the thread that owns the device stream \
       it is read on (a feed's: the thread that started it), never on the feed's worker or a job of its pool"
    );
  }
}
