//! Blocking code and the runtime: `block_on`, `compute`, `ordered`, a cancel from another thread, and the refusal on
//! a rayon worker.
//!
//! `cargo run -p the-io --example bridge`
//!
//! A plain thread waits for a future with [`the_io::block_on`]. The future hands CPU work to rayon with
//! [`the_io::compute`] and runs eight such jobs, three at a time, with [`the_io::ordered`]. Each result equals the
//! serial one. A cancel fired from another thread ends a wait that would never end, and the same call on a rayon
//! worker is refused instead of holding the worker.

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use the_io::IoError;
use the_store::Cancel;

/// How many indices the `ordered` step runs.
const COUNT: usize = 8;

/// The most `ordered` futures in flight.
const LIMIT: usize = 3;

/// How long the cancelling thread waits before it fires.
const FIRE_AFTER: Duration = Duration::from_millis(50);

/// The most time a cancelled `block_on` may take, counted from the start of the wait.
const WAKE_WITHIN: Duration = Duration::from_secs(5);

/// The sum of the squares below `n`, on rayon's pool.
fn square_sum(n: u64) -> u64 {
  (0..n).into_par_iter().map(|i| i * i).sum()
}

/// The same sum, on this thread.
fn serial_square_sum(n: u64) -> u64 {
  (0..n).map(|i| i * i).sum()
}

/// Runs the four steps and asserts what each promises.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let cancel = Cancel::new();

  // 1. A future that awaits `compute`: the value equals the serial one.
  let parallel = the_io::block_on(the_io::compute(None, &cancel, |_| square_sum(10_000)), &cancel)??;

  assert_eq!(parallel, serial_square_sum(10_000));

  println!("1. compute: {parallel} on rayon's pool, equal to the serial sum");

  // 2. `ordered`: eight indices, three at a time, collected by index whatever order they end in.
  let limit = NonZeroUsize::new(LIMIT).ok_or(IoError::Closed)?;
  let each = |index: usize, child: Cancel| async move {
    let n = u64::try_from(index + 1).map_err(|_| IoError::Closed)?;

    the_io::compute(None, &child, move |_| square_sum(n * 1_000)).await
  };
  let sums = the_io::block_on(the_io::ordered(COUNT, limit, cancel.clone(), each), &cancel)??;
  let expected: Vec<u64> = (1..=COUNT as u64).map(|n| serial_square_sum(n * 1_000)).collect();

  assert_eq!(sums, expected);

  println!("2. ordered: {COUNT} results at limit {LIMIT}, by index, equal to the serial ones");

  // 3. A cancel from another thread ends a wait that would never end, at once.
  let stop = Cancel::new();
  let firer = {
    let stop = stop.clone();

    std::thread::spawn(move || {
      std::thread::sleep(FIRE_AFTER);
      stop.cancel();
    })
  };
  let started = Instant::now();
  let ended = the_io::block_on(std::future::pending::<()>(), &stop);

  firer.join().map_err(|_| IoError::Closed)?;

  assert!(
    matches!(ended, Err(IoError::Cancelled)),
    "a fired cancel ends the wait: {ended:?}"
  );
  assert!(started.elapsed() < WAKE_WITHIN, "the wait ended at once");

  println!("3. cancel: a pending block_on ended with Cancelled when another thread fired");

  // 4. On a rayon worker the blocking call is refused, so the worker is never held while it waits on the runtime.
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
  let refused = pool.install(|| the_io::block_on(async { 1 }, &Cancel::new()));

  assert!(
    matches!(refused, Err(IoError::SyncOnWorker { .. })),
    "a rayon worker is refused: {refused:?}"
  );

  println!("4. rayon worker: block_on is refused with SyncOnWorker");

  Ok(())
}
