//! [`apart`]: running work that holds a lock where no other job can reach the thread holding it.

use std::cell::Cell;
use std::sync::{Condvar, Mutex, PoisonError};

use rayon::ThreadPool;

thread_local! {
  /// Whether this thread is a worker of an `apart` pool: work started here is already apart.
  static APART: Cell<bool> = const { Cell::new(false) };
}

/// The pools `apart` lends: idle ones by size, how many exist, and how many threads are lent.
struct Pools {
  /// Pools not lent, with their thread counts.
  idle: Vec<(usize, ThreadPool)>,
  /// Pools that exist, lent or idle.
  built: usize,
  /// Threads of the pools lent now.
  lent: usize,
}

/// Every pool `apart` has built.
static POOLS: Mutex<Pools> = Mutex::new(Pools {
  idle: Vec::new(),
  built: 0,
  lent: 0,
});

/// Signalled when a pool is given back.
static RETURNED: Condvar = Condvar::new();

/// The cores: lent pools share twice as many threads, and at most twice as many pools exist.
fn cores() -> usize {
  std::thread::available_parallelism().map_or(1, usize::from)
}

/// Lends a pool of what remains of the thread budget (twice the cores), at most `wanted` threads and at least one: an
/// idle one of that size, a new one while fewer than twice the cores exist, else the first given back.
///
/// # Arguments
///
/// * `wanted` - the caller's thread count.
///
/// # Errors
///
/// [`std::io::Error`] if a pool must be built and cannot be.
fn lend(wanted: usize) -> std::io::Result<(usize, ThreadPool)> {
  let mut pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);

  loop {
    let size = (2 * cores()).saturating_sub(pools.lent).clamp(1, wanted.max(1));

    if let Some(at) = pools.idle.iter().position(|(threads, _)| *threads == size) {
      pools.lent += size;
      return Ok((size, pools.idle.swap_remove(at).1));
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
        let mut pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);
        pools.built -= 1;
        pools.lent -= size;
        RETURNED.notify_one();
      }

      return built.map(|pool| (size, pool));
    }

    pools = RETURNED.wait(pools).unwrap_or_else(PoisonError::into_inner);
  }
}

/// Gives back a pool [`lend`] lent, keeping it idle unless the idle pools already hold the thread budget.
///
/// # Arguments
///
/// * `threads` - its thread count.
/// * `pool` - the pool.
fn give_back(threads: usize, pool: ThreadPool) {
  let mut pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);
  pools.lent -= threads;

  let idle: usize = pools.idle.iter().map(|(size, _)| size).sum();

  if idle + threads <= 2 * cores() {
    pools.idle.push((threads, pool));
  } else {
    pools.built -= 1;
    drop(pools);
    drop(pool);
  }

  RETURNED.notify_one();
}

// A thread holding a lock while it waits on its own parallel jobs may, as a rayon worker, take another job meanwhile;
// if that job asks for the same lock, the thread waits on itself for ever (a per-key `flock` on a second descriptor,
// a `Mutex`). Work run here holds its locks on a worker of a pool lent to it alone, entered from a thread that takes
// no outside job; its parallel jobs run on that pool, which threads blocked on those locks cannot stall. Pools are
// kept and lent again. Lent pools share a budget of twice the cores in threads: the first gets as many as its caller
// has, later ones what remains, at least one each (a full pool per call cost about a quarter more CPU where many
// builds ran at once, in idle workers' spinning). At most twice the cores in pools exist; a caller finding none waits
// for one, which cannot deadlock, since a pool's work never needs another pool: work started on a pool's worker runs
// there, inline. Work must not call `apart` from threads it spawns itself.
// The caller's span crosses; a scoped `tracing` dispatcher does not (setting the caller's as a scoped default on the
// pool's worker stopped the engine's events reaching Python's `logging`).
/// Runs `work` apart: on a worker of a rayon pool lent to it alone (as large as the caller's while the thread budget
/// allows), inside the caller's `tracing` span; inline when already apart.
///
/// # Errors
///
/// [`std::io::Error`] if the thread entering the pool, or the pool, cannot be made.
///
/// # Panics
///
/// If `work` panics, with its panic.
///
/// # Examples
///
/// ```
/// use rayon::prelude::*;
///
/// let sum: u64 = the_store::apart(|| (1..=100_u64).into_par_iter().sum())?;
/// assert_eq!(sum, 5050);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn apart<T: Send>(work: impl FnOnce() -> T + Send) -> std::io::Result<T> {
  if APART.get() {
    return Ok(work());
  }

  let (threads, pool) = lend(rayon::current_num_threads())?;
  let span = tracing::Span::current();

  let joined = std::thread::scope(|scope| {
    std::thread::Builder::new()
      .name("the-store apart".to_owned())
      .spawn_scoped(scope, || pool.install(|| span.in_scope(work)))
      .map(std::thread::ScopedJoinHandle::join)
  });

  give_back(threads, pool);

  match joined? {
    Ok(value) => Ok(value),
    Err(panic) => std::panic::resume_unwind(panic),
  }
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
  fn a_panic_reaches_the_caller_and_the_pool_is_given_back() {
    let caught = std::panic::catch_unwind(|| apart(|| panic!("in the work")));
    assert!(caught.is_err());
    assert!(apart(|| 1).is_ok(), "pools are still lent");
  }
}
