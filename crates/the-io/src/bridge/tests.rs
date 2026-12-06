//! `compute` and `blocking`: where the work runs, what a panic or a dropped future does, results that do not depend on
//! the thread count, a fork, and `shutdown`.

use std::sync::mpsc;
use std::time::Duration;

use rayon::prelude::*;

use super::*;
use crate::testing::{PATIENCE, SHORT, on_user_runtime};
use crate::{Shutdown, block_on, shutdown};

/// The values each pool computes in the thread-count test.
const VALUES: u32 = 10_000;

/// A pool of `threads` threads.
fn pool_of(threads: usize) -> Arc<ThreadPool> {
  Arc::new(
    rayon::ThreadPoolBuilder::new()
      .num_threads(threads)
      .build()
      .expect("the pool builds"),
  )
}

#[test]
fn compute_returns_the_value_from_the_given_pool_and_the_global_one() -> Result<(), IoError> {
  let cancel = Cancel::new();
  let pool = pool_of(1);
  let mine = pool.current_num_threads();

  let given = block_on(compute(Some(&pool), &cancel, |_| rayon::current_num_threads()), &cancel)??;
  let global = block_on(
    compute(None, &cancel, |_| rayon::current_thread_index().is_some()),
    &cancel,
  )??;

  assert_eq!(given, mine, "the work ran on the given pool");
  assert!(global, "the work ran on a worker of the global pool");

  let cancelled = Cancel::new();
  cancelled.cancel();

  assert!(matches!(
    block_on(compute(None, &cancelled, |_| 1), &cancel)?,
    Err(IoError::Cancelled)
  ));

  Ok(())
}

#[test]
fn a_panic_in_compute_is_panicked() -> Result<(), IoError> {
  let cancel = Cancel::new();
  let result = block_on(
    compute(None, &cancel, |_| -> u8 { panic!("the work gave up") }),
    &cancel,
  )?;

  assert!(
    matches!(&result, Err(IoError::Panicked { what }) if what == "the work gave up"),
    "{result:?}"
  );

  Ok(())
}

#[test]
fn dropping_a_compute_future_fires_its_cancel() {
  let cancel = Cancel::new();
  let (sender, receiver) = mpsc::channel();
  let pool = pool_of(1);
  let future = compute(Some(&pool), &cancel, move |child| {
    let fired = child.wait_timeout(PATIENCE);
    let _ = sender.send(fired);
  });

  drop(future);

  assert_eq!(
    receiver.recv_timeout(PATIENCE).ok(),
    Some(true),
    "the work saw its cancel fire"
  );
  assert!(!cancel.is_cancelled(), "the caller's cancel is left alone");
}

#[test]
fn compute_results_are_equal_on_one_thread_and_on_many() -> Result<(), IoError> {
  let cancel = Cancel::new();
  let cores = std::thread::available_parallelism().map_or(1, usize::from);
  let work = |_: &Cancel| -> Vec<f64> { (0..VALUES).into_par_iter().map(|i| f64::from(i).sqrt().sin()).collect() };

  let one = block_on(compute(Some(&pool_of(1)), &cancel, work), &cancel)??;
  let many = block_on(compute(Some(&pool_of(cores)), &cancel, work), &cancel)??;

  assert_eq!(one.len(), many.len());
  assert!(
    one.iter().zip(&many).all(|(a, b)| a.to_bits() == b.to_bits()),
    "bit for bit"
  );

  Ok(())
}

#[test]
fn blocking_runs_on_the_lane_it_names() -> Result<(), IoError> {
  let cancel = Cancel::new();
  let name = |_: &Cancel| std::thread::current().name().map_or_else(String::new, str::to_owned);

  let leaf = block_on(blocking(Lane::Leaf, &cancel, name), &cancel)??;
  let call = block_on(blocking(Lane::Call, &cancel, name), &cancel)??;

  assert!(leaf.starts_with("the-store leaf"), "{leaf}");
  assert!(call.starts_with("the-store call"), "{call}");

  Ok(())
}

#[test]
fn compute_in_a_forked_child_is_refused_on_the_global_pool() {
  let cancel = Cancel::new();
  let parent = std::process::id();
  let child = parent.wrapping_add(1);

  // The first use records this process as the parent, whichever test came first.
  assert!(!forked(parent));

  let refused = on_user_runtime(compute_at(child, None, &cancel, |_| 1));
  let given = on_user_runtime(compute_at(child, Some(&pool_of(1)), &cancel, |_| 1));
  let leaf = on_user_runtime(blocking(Lane::Leaf, &cancel, |_| 1));

  assert!(matches!(refused, Err(IoError::Forked)), "{refused:?}");
  assert_eq!(given.ok(), Some(1), "a pool the caller passes is the caller's");
  assert_eq!(leaf.ok(), Some(1), "the lanes are built again in a child");
}

#[test]
fn shutdown_waits_for_a_job_in_flight() {
  let cancel = Cancel::new();
  let release = Cancel::new();
  let hold = release.clone();
  let job = blocking(Lane::Call, &cancel, move |_| hold.wait());

  let seen = std::thread::scope(|scope| {
    let waiter = scope.spawn(|| (shutdown(PATIENCE), release.is_cancelled()));

    std::thread::sleep(SHORT);
    release.cancel();

    waiter.join().expect("the waiter runs")
  });

  assert_eq!(
    seen,
    (
      Shutdown {
        finished: true,
        jobs_left: 0
      },
      true
    ),
    "it returned only after the job ended"
  );
  drop(job);
}

#[test]
fn shutdown_returns_at_its_limit_and_says_what_is_left() {
  let cancel = Cancel::new();
  let release = Cancel::new();
  let hold = release.clone();
  let job = blocking(Lane::Call, &cancel, move |_| hold.wait());

  let seen = shutdown(Duration::from_millis(1));

  assert!(!seen.finished);
  assert!(seen.jobs_left >= 1, "{seen:?}");

  release.cancel();
  drop(job);
}
