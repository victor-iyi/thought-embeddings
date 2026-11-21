//! Where blocking work runs beside an async runtime: the store's two bounded file lanes, the flag that marks a runtime
//! thread, [`Permits`] that blocking and async callers share, and values built once per process.
//!
//! A runtime thread must never block: the store's entry points, its waits and [`Permits::acquire_blocking`] check
//! [`on_runtime`] in debug builds and panic, naming the call and the fix (run it on a lane). Lanes are rayon pools of
//! their own: [`Lane::Leaf`] for single file calls that take no lock, [`Lane::Call`] for whole store calls. A leaf
//! thread never takes a key lock and never enters [`apart`](crate::apart), so a call that holds a lock can always fan
//! out to the leaf lane and wait for it.
//!
//! ```
//! use the_store::io::{self, Lane};
//!
//! let leaf = io::pool(Lane::Leaf);
//! let name = leaf.install(|| std::thread::current().name().map(str::to_owned));
//!
//! assert!(name.is_some_and(|name| name.starts_with("the-store leaf")));
//! assert!(!io::on_runtime(), "an ordinary thread is not a runtime thread");
//! ```

mod per_process;
mod permits;

use std::cell::Cell;
use std::ffi::OsString;
use std::ops::RangeInclusive;

use rayon::ThreadPool;

pub use per_process::PerProcess;
pub use permits::{Acquire, HASH, LONG_CALLS, Permit, Permits};

/// The threads of the leaf lane unless `THE_IO_THREADS` says otherwise.
pub(crate) const LEAF_THREADS: usize = 16;

/// The bounds `THE_IO_THREADS` is clamped to.
pub(crate) const LEAF_BOUNDS: RangeInclusive<usize> = 1..=64;

/// The threads of the call lane unless `THE_IO_CALLS` says otherwise.
pub(crate) const CALL_THREADS: usize = 8;

/// The bounds `THE_IO_CALLS` is clamped to.
pub(crate) const CALL_BOUNDS: RangeInclusive<usize> = 1..=32;

thread_local! {
  /// Whether this thread belongs to the async runtime: set once, by the runtime's thread-start hook.
  static RUNTIME: Cell<bool> = const { Cell::new(false) };

  /// The lane this thread is a worker of, if any.
  static LANE: Cell<Option<Lane>> = const { Cell::new(None) };
}

/// One of the store's two pools for blocking work.
///
/// # Examples
///
/// ```
/// use the_store::io::{self, Lane};
///
/// assert!(io::pool(Lane::Call).current_num_threads() >= 1);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane {
  /// Single file calls (a copy, a read, a hash) that take no key lock and never enter [`apart`](crate::apart):
  /// `THE_IO_THREADS` threads, 16 by default, clamped to 1..=64.
  Leaf,
  /// Whole store calls, which may take key locks and enter [`apart`](crate::apart): `THE_IO_CALLS` threads, 8 by
  /// default, clamped to 1..=32.
  Call,
}

impl Lane {
  /// The lane's name, as its threads carry it.
  const fn name(self) -> &'static str {
    match self {
      Self::Leaf => "leaf",
      Self::Call => "call",
    }
  }

  /// The variable that sets the lane's threads.
  const fn knob(self) -> &'static str {
    match self {
      Self::Leaf => "THE_IO_THREADS",
      Self::Call => "THE_IO_CALLS",
    }
  }

  /// The lane's process-wide pool, built on first use.
  fn cell(self) -> &'static PerProcess<ThreadPool> {
    /// The leaf lane.
    static LEAF: PerProcess<ThreadPool> = PerProcess::new();
    /// The call lane.
    static CALL: PerProcess<ThreadPool> = PerProcess::new();

    match self {
      Self::Leaf => &LEAF,
      Self::Call => &CALL,
    }
  }
}

/// The threads `lane` gets in this process: its knob, read through [`env_var`](crate::env_var).
pub(crate) fn lane_threads(lane: Lane) -> usize {
  lane_threads_from(lane, crate::env_var(lane.knob()))
}

/// The threads `lane` gets when its knob holds `value`.
pub(crate) fn lane_threads_from(lane: Lane, value: Option<OsString>) -> usize {
  match lane {
    Lane::Leaf => knob(lane.knob(), value, LEAF_THREADS, LEAF_BOUNDS),
    Lane::Call => knob(lane.knob(), value, CALL_THREADS, CALL_BOUNDS),
  }
}

/// The pool of `lane`, built on first use in this process (and built again in a forked child).
///
/// # Panics
///
/// If the operating system refuses the pool's threads; [`try_pool`] returns that as an error.
///
/// # Examples
///
/// ```
/// use the_store::io::{self, Lane};
///
/// assert!(std::ptr::eq(io::pool(Lane::Leaf), io::pool(Lane::Leaf)), "one pool per lane");
/// ```
#[must_use]
pub fn pool(lane: Lane) -> &'static ThreadPool {
  match try_pool(lane) {
    Ok(pool) => pool,
    Err(error) => panic!("the {} lane cannot start its threads: {error}", lane.name()),
  }
}

/// The pool of `lane`, built on first use in this process (and built again in a forked child).
///
/// # Errors
///
/// [`std::io::Error`] if the operating system refuses the pool's threads.
///
/// # Examples
///
/// ```
/// use the_store::io::{self, Lane};
///
/// let pool = io::try_pool(Lane::Call)?;
/// assert_eq!(pool.install(|| 6 * 7), 42);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn try_pool(lane: Lane) -> std::io::Result<&'static ThreadPool> {
  lane.cell().get_or_try_init(|| build_lane(lane, lane_threads(lane)))
}

/// Builds a pool of `threads` threads for `lane`, each knowing its lane.
///
/// # Errors
///
/// [`std::io::Error`] if the operating system refuses the threads.
pub(crate) fn build_lane(lane: Lane, threads: usize) -> std::io::Result<ThreadPool> {
  rayon::ThreadPoolBuilder::new()
    .num_threads(threads)
    .thread_name(move |i| format!("the-store {} {i}", lane.name()))
    .start_handler(move |_| LANE.set(Some(lane)))
    .build()
    .map_err(std::io::Error::other)
}

/// The lane this thread is a worker of, if any.
pub(crate) fn lane() -> Option<Lane> {
  LANE.get()
}

/// Whether this thread belongs to the async runtime, where nothing may block.
///
/// # Examples
///
/// ```
/// assert!(!the_store::io::on_runtime());
/// ```
#[must_use]
pub fn on_runtime() -> bool {
  RUNTIME.get()
}

/// Marks this thread as a runtime thread for good; its one caller is the runtime's thread-start hook in `the-io`.
#[doc(hidden)]
pub fn mark_runtime_thread() {
  RUNTIME.set(true);
}

/// Panics in debug builds when this thread is a runtime thread: `what` blocks, and a runtime thread must not.
pub(crate) fn assert_off_runtime(what: &'static str) {
  debug_assert!(
    !on_runtime(),
    "`{what}` blocks, and this is an async runtime thread: run it with `the_io::blocking` on a lane"
  );
}

/// Panics in debug builds when this thread is a leaf-lane worker: `what` may wait on a lock or a wake a leaf job holds
/// up.
pub(crate) fn assert_off_leaf(what: &'static str) {
  debug_assert!(
    lane() != Some(Lane::Leaf),
    "`{what}` on a leaf-lane thread: a leaf job takes no lock and never enters `apart`; run it on the call lane"
  );
}

/// The value of a numeric knob: `value` parsed, clamped to `bounds`; `default` when unset, empty or not a number.
///
/// Each fallback and each clamp logs one warning naming `name`. It is the parse of every `the-io` and lane knob.
///
/// # Examples
///
/// ```
/// use the_store::io::knob;
///
/// assert_eq!(knob("THE_EXAMPLE", None, 16, 1..=64), 16);
/// assert_eq!(knob("THE_EXAMPLE", Some("100".into()), 16, 1..=64), 64);
/// assert_eq!(knob("THE_EXAMPLE", Some("many".into()), 16, 1..=64), 16);
/// ```
#[doc(hidden)]
#[must_use]
pub fn knob(name: &str, value: Option<OsString>, default: usize, bounds: RangeInclusive<usize>) -> usize {
  let Some(value) = value else { return default };
  let text = value.to_string_lossy();

  let Ok(parsed) = text.trim().parse::<usize>() else {
    tracing::warn!(name, value = %text, default, "not a whole number; the default is used");

    return default;
  };

  let clamped = parsed.clamp(*bounds.start(), *bounds.end());

  if clamped != parsed {
    tracing::warn!(name, value = parsed, used = clamped, "out of range; clamped");
  }

  clamped
}

#[cfg(test)]
mod tests;
