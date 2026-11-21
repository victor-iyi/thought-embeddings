//! What the crate's unit tests share: the result type, one lock for tests that must not overlap, a barrier that gives
//! up, and a re-run of a test in a child process.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// What every test returns.
pub(crate) type TestResult = Result<(), Box<dyn std::error::Error>>;

/// How long a test waits for something that should happen soon before it calls it stuck.
pub(crate) const PATIENCE: Duration = Duration::from_secs(30);

/// The variable that tells a re-run test binary which test it runs as a child.
const CHILD: &str = "THE_HUB_TEST_CHILD";

/// Held by every test that counts process-wide numbers or holds network permits across a barrier.
static SERIAL: Mutex<()> = Mutex::new(());

/// Takes the lock of the tests that must run alone: the network budget and the read counters are per process, and two
/// tests that each hold replies at a barrier could split the permits between them and both wait.
pub(crate) fn serial() -> MutexGuard<'static, ()> {
  SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A barrier of `parties` that gives up after [`PATIENCE`], so a mistake fails a test instead of hanging it.
#[derive(Debug)]
pub(crate) struct Barrier {
  /// How many must arrive.
  parties: usize,
  /// How many have.
  arrived: Mutex<usize>,
  /// Woken when the last one arrives.
  all: Condvar,
}

impl Barrier {
  /// A barrier that opens once `parties` have arrived.
  pub(crate) const fn new(parties: usize) -> Self {
    Self {
      parties,
      arrived: Mutex::new(0),
      all: Condvar::new(),
    }
  }

  /// Arrives and waits for the others; `false` if they did not all come within [`PATIENCE`].
  pub(crate) fn wait(&self) -> bool {
    let mut arrived = self.arrived.lock().unwrap_or_else(PoisonError::into_inner);
    *arrived += 1;

    if *arrived >= self.parties {
      self.all.notify_all();

      return true;
    }

    let (arrived, timeout) = self
      .all
      .wait_timeout_while(arrived, PATIENCE, |arrived| *arrived < self.parties)
      .unwrap_or_else(PoisonError::into_inner);

    drop(arrived);

    !timeout.timed_out()
  }
}

/// Runs `body` in a child process of this test binary, as the test `test` (its full path below the crate) alone, with
/// `THE_NO_DOTENV` set and `env` added; in that child it runs `body` itself. The pools, the lanes and the network
/// budget are sized once per process, so a test of their sizes needs a process of its own.
pub(crate) fn in_child(test: &str, env: &[(&str, &str)], body: impl FnOnce() -> TestResult) -> TestResult {
  if std::env::var(CHILD).is_ok_and(|child| child == test) {
    return body();
  }

  let output = std::process::Command::new(std::env::current_exe()?)
    .args([test, "--exact", "--test-threads", "1", "--nocapture"])
    .env(CHILD, test)
    .env("THE_NO_DOTENV", "1")
    .envs(env.iter().copied())
    .output()?;

  let (out, err) = (
    String::from_utf8_lossy(&output.stdout),
    String::from_utf8_lossy(&output.stderr),
  );

  if !output.status.success() || !out.contains("1 passed") {
    return Err(format!("{test} failed in its child process:\n{out}\n{err}").into());
  }

  Ok(())
}
