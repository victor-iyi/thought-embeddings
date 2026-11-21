//! [`apart`]: running work that holds a lock where no other job can reach the thread holding it.

use std::cell::Cell;
use std::sync::{Condvar, Mutex, PoisonError};

use rayon::ThreadPool;

thread_local! {
  /// Whether this thread is a worker of an `apart` pool: work started here is already apart.
  static APART: Cell<bool> = const { Cell::new(false) };
}

/// The pools `apart` lends: idle ones by size, how many exist, and how many threads are lent.
pub(crate) struct Pools {
  /// Pools not lent, with their thread counts.
  idle: Vec<(usize, ThreadPool)>,
  /// Pools that exist, lent or idle.
  built: usize,
  /// Threads of the pools lent now.
  lent: usize,
  /// The process these counts belong to; 0 before first use.
  pid: u32,
}

impl Pools {
  /// No pool built yet.
  pub(crate) const fn new() -> Self {
    Self {
      idle: Vec::new(),
      built: 0,
      lent: 0,
      pid: 0,
    }
  }

  /// Makes these the counts of process `pid`: in a forked child, every pool of the parent is forgotten.
  ///
  /// A child holds the parent's pools without their threads, so it can neither use nor drop them.
  fn adopt(&mut self, pid: u32) {
    if self.pid == pid {
      return;
    }

    if self.pid != 0 {
      for (_, pool) in self.idle.drain(..) {
        std::mem::forget(pool);
      }

      self.built = 0;
      self.lent = 0;
    }

    self.pid = pid;
  }

  /// How many pools exist, how many threads are lent, and how many pools are idle.
  #[cfg(test)]
  pub(crate) fn counts(&self) -> (usize, usize, usize) {
    (self.built, self.lent, self.idle.len())
  }
}

/// A pool [`lend_in`] lent: its thread count and the process it was lent in.
pub(crate) struct Lease {
  /// The pool's threads.
  threads: usize,
  /// The pool.
  pool: ThreadPool,
  /// The process it was lent in: given back in another (a forked child), it is forgotten.
  pid: u32,
}

/// Every pool `apart` has built.
static POOLS: Mutex<Pools> = Mutex::new(Pools::new());

/// Signalled when a pool is given back.
static RETURNED: Condvar = Condvar::new();

/// The cores: lent pools share twice as many threads, and at most twice as many pools exist.
fn cores() -> usize {
  std::thread::available_parallelism().map_or(1, usize::from)
}

/// Lends a pool of what remains of the thread budget (twice the cores) from `POOLS`, in process `pid`: at most
/// `wanted` threads, at least one.
///
/// `wanted` is the caller's own thread count. The pool is an idle one of that size, or a new one while fewer than
/// twice the cores exist, or else the first one given back.
///
/// # Errors
///
/// [`std::io::Error`] if a pool must be built and cannot be.
pub(crate) fn lend_in(all: &Mutex<Pools>, returned: &Condvar, pid: u32, wanted: usize) -> std::io::Result<Lease> {
  let mut pools = all.lock().unwrap_or_else(PoisonError::into_inner);

  loop {
    pools.adopt(pid);

    let size = (2 * cores()).saturating_sub(pools.lent).clamp(1, wanted.max(1));

    if let Some(at) = pools.idle.iter().position(|(threads, _)| *threads == size) {
      pools.lent += size;

      return Ok(Lease {
        threads: size,
        pool: pools.idle.swap_remove(at).1,
        pid,
      });
    }

    // An idle pool of another size makes room for one of this size.
    if pools.built >= 2 * cores() && !pools.idle.is_empty() {
      pools.idle.swap_remove(0);
      pools.built -= 1;
    }

    if pools.built < 2 * cores() {
      pools.built += 1;
      pools.lent += size;
      drop(pools);

      let built = rayon::ThreadPoolBuilder::new()
        .num_threads(size)
        .thread_name(|i| format!("the-store apart {i}"))
        .start_handler(|_| APART.set(true))
        .build()
        .map_err(std::io::Error::other);

      if built.is_err() {
        let mut pools = all.lock().unwrap_or_else(PoisonError::into_inner);

        if pools.pid == pid {
          pools.built -= 1;
          pools.lent -= size;
        }

        returned.notify_one();
      }

      return built.map(|pool| Lease {
        threads: size,
        pool,
        pid,
      });
    }

    pools = returned.wait(pools).unwrap_or_else(PoisonError::into_inner);
  }
}

/// Gives back to `all`, in process `pid`, a pool that [`lend_in`] lent.
///
/// The pool is kept idle, unless the idle pools already hold the thread budget. A pool lent in another process (the
/// parent of this forked child) is forgotten: its threads are not here.
pub(crate) fn give_back_in(all: &Mutex<Pools>, returned: &Condvar, pid: u32, lease: Lease) {
  let mut pools = all.lock().unwrap_or_else(PoisonError::into_inner);
  pools.adopt(pid);

  if lease.pid != pid {
    drop(pools);
    std::mem::forget(lease.pool);

    return;
  }

  pools.lent -= lease.threads;

  let idle: usize = pools.idle.iter().map(|(size, _)| size).sum();

  if idle + lease.threads <= 2 * cores() {
    pools.idle.push((lease.threads, lease.pool));
  } else {
    pools.built -= 1;
    drop(pools);
    drop(lease.pool);
  }

  returned.notify_one();
}

// A thread holding a lock while it waits on its own parallel jobs may, as a rayon worker, take another job meanwhile;
// if that job asks for the same lock, the thread waits on itself for ever (a per-key `flock` on a second descriptor,
// a `Mutex`). Work run here holds its locks on a worker of a pool lent to it alone, entered from a thread that takes
// no outside job; its parallel jobs run on that pool, which threads blocked on those locks cannot stall. Pools are
// kept and lent again. Lent pools share a budget of twice the cores in threads: the first gets as many as its caller
// has, later ones what remains, at least one each (a full pool per call spent CPU on idle workers' spinning where
// many builds ran at once). At most twice the cores in pools exist; a caller finding none waits for one, which cannot
// deadlock, since a pool's work never needs another pool: work started on a pool's worker runs there, inline. Work
// must not call `apart` from threads it spawns itself. A forked child forgets the parent's pools (their threads are not
// there) and builds its own. A leaf-lane thread never enters, and an async runtime thread never blocks here.
// The caller's span crosses; a scoped `tracing` dispatcher does not (setting the caller's as a scoped default on the
// pool's worker stopped the engine's events reaching Python's `logging`).
/// Runs `work` apart: on a rayon pool lent to this call alone, where no outside job can reach its threads.
///
/// Use it whenever work holds a lock (a file lock, a `Mutex`) while it waits on its own parallel jobs. On a shared
/// pool, the thread holding the lock may pick up another job while it waits. If that job asks for the same lock, the
/// thread waits on itself for ever. Run apart, the work's parallel jobs stay on the lent pool, so that cannot happen.
/// The store runs everything it does under a key's lock this way. A caller outside the store needs it only for a
/// lock of its own that spans rayon work.
///
/// The pool is as large as the caller's while the thread budget (twice the cores) allows, and has at least one
/// thread. `work` runs inside the caller's `tracing` span. A call made from inside `apart` runs inline, on the pool
/// it is already on. The one thing `work` must not do is call `apart` from a thread it spawned itself: that call
/// needs a second pool while the first is still held, and can wait for ever when none is free.
///
/// # Errors
///
/// [`std::io::Error`] if the thread entering the pool, or the pool, cannot be made.
///
/// # Panics
///
/// If `work` panics, with its panic. In debug builds, when called on an async runtime thread or a leaf-lane thread
/// ([`io::Lane::Leaf`](crate::io::Lane::Leaf)).
///
/// # Examples
///
/// A lock held across parallel work:
///
/// ```
/// use std::sync::Mutex;
///
/// use rayon::prelude::*;
///
/// let total = Mutex::new(0_u64);
///
/// the_store::apart(|| {
///   let mut total = total.lock().expect("no holder panicked");
///
///   // These jobs run on the lent pool. No job from outside can run on this thread while it holds the lock.
///   *total += (1..=100_u64).into_par_iter().sum::<u64>();
/// })?;
///
/// assert_eq!(total.into_inner().expect("no holder panicked"), 5050);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn apart<T: Send>(work: impl FnOnce() -> T + Send) -> std::io::Result<T> {
  crate::io::assert_off_runtime("apart");
  crate::io::assert_off_leaf("apart");

  if APART.get() {
    return Ok(work());
  }

  let pid = std::process::id();
  let lease = lend_in(&POOLS, &RETURNED, pid, rayon::current_num_threads())?;
  let pool = &lease.pool;
  let span = tracing::Span::current();

  let joined = std::thread::scope(|scope| {
    std::thread::Builder::new()
      .name("the-store apart".to_owned())
      .spawn_scoped(scope, || pool.install(|| span.in_scope(work)))
      .map(std::thread::ScopedJoinHandle::join)
  });

  give_back_in(&POOLS, &RETURNED, pid, lease);

  match joined? {
    Ok(value) => Ok(value),
    Err(panic) => std::panic::resume_unwind(panic),
  }
}

// A caller that wants to fan work out over several keys must do so before it is apart: on a lent pool, two producers
// side by side could each hold a key's lock on a thread the other's jobs reach.
/// Whether the current thread already runs apart: it is a worker of a pool [`apart`] lent.
///
/// Work started here runs inline when it calls [`apart`] again. So code that wants to produce several artifacts side
/// by side (each under its own key's lock) asks this first. It fans out only when the answer is `false`, and takes
/// them one at a time otherwise.
///
/// # Examples
///
/// ```
/// assert!(!the_store::is_apart(), "an ordinary thread");
///
/// let inside = the_store::apart(the_store::is_apart)?;
/// assert!(inside, "the work runs on a lent pool");
///
/// // Jobs the work hands to rayon stay on that pool.
/// let jobs = the_store::apart(|| rayon::join(the_store::is_apart, the_store::is_apart))?;
/// assert_eq!(jobs, (true, true));
/// # Ok::<(), std::io::Error>(())
/// ```
#[must_use]
pub fn is_apart() -> bool {
  APART.get()
}

#[cfg(test)]
mod tests {
  use rayon::prelude::*;

  use super::*;

  #[test]
  fn nested_work_runs_inline_and_pools_are_lent_again() -> std::io::Result<()> {
    let inner = apart(|| apart(|| APART.get()))?;
    assert!(inner?, "a nested call runs on the outer pool's worker");

    for _ in 0..50 {
      assert_eq!(apart(|| (0..1000_u32).into_par_iter().sum::<u32>())?, 499_500);
    }

    let pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);

    assert!(
      pools.built <= 2 * cores(),
      "{} pools for {} cores",
      pools.built,
      cores()
    );

    Ok(())
  }

  #[test]
  fn a_thread_is_apart_only_inside_the_work_and_its_parallel_jobs() -> std::io::Result<()> {
    assert!(!is_apart(), "the test's own thread");

    let (entry, jobs) = apart(|| {
      let jobs: Vec<bool> = (0..64).into_par_iter().map(|_| is_apart()).collect();

      (is_apart(), jobs)
    })?;

    assert!(entry, "the thread that runs the work");
    assert!(jobs.iter().all(|&apart| apart), "every job of the work");
    assert!(!is_apart(), "the caller is not apart once the work is done");

    Ok(())
  }

  #[test]
  fn a_panic_reaches_the_caller_and_the_pool_is_given_back() {
    let caught = std::panic::catch_unwind(|| apart(|| panic!("in the work")));
    assert!(caught.is_err());
    assert!(apart(|| 1).is_ok(), "pools are still lent");
  }
}
