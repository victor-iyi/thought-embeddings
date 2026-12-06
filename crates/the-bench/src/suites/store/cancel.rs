//! Cancellation: one cancel waking many waiting threads, and firing many children.

use std::sync::mpsc;
use std::sync::{Arc, Barrier};
use std::thread;

use the::store::Cancel;

use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Threads in `wait()` that one cancel wakes, in `cancel/wake`.
const WAITERS: usize = 64;

/// Children of the one root that `cancel/child-fanout` fires.
const CHILDREN: usize = 1_000;

/// The cancellation benchmarks: `cancel/wake` and `cancel/child-fanout`.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("cancel/wake", |b| {
    let pool = Waiters::start();

    b.throughput_items(WAITERS as u64);
    let measured = b.try_iter_with_setup(
      || Ok(pool.arm()),
      |cancel| {
        cancel.cancel();
        let returned = pool.returned();

        check(returned == WAITERS, "every waiting thread returns after the cancel")
      },
    );
    pool.stop();

    measured
  })?;

  suite.bench("cancel/child-fanout", |b| {
    b.throughput_items(CHILDREN as u64);
    b.try_iter_with_setup(
      || {
        let root = Cancel::new();
        let children: Vec<Cancel> = (0..CHILDREN).map(|_| root.child()).collect();

        Ok((root, children))
      },
      |(root, children)| {
        root.cancel();
        let fired = children.iter().filter(|child| child.is_cancelled()).count();

        check(fired == CHILDREN, "every child is cancelled with its root")?;

        Ok((root, children))
      },
    )
  })
}

/// `WAITERS` threads kept for the whole benchmark, each waiting on the `Cancel` it is handed.
struct Waiters {
  /// One sender per thread: a `Cancel` to wait on, or `None` to stop.
  handles: Vec<mpsc::Sender<Option<Cancel>>>,
  /// Met by every thread and the caller once each thread holds the new `Cancel`.
  armed: Arc<Barrier>,
  /// One message per thread that returned from `wait()`.
  done: mpsc::Receiver<()>,
  /// The threads, joined by [`Waiters::stop`].
  threads: Vec<thread::JoinHandle<()>>,
}

impl Waiters {
  /// Starts the threads, each waiting for its first `Cancel`.
  fn start() -> Self {
    let armed = Arc::new(Barrier::new(WAITERS + 1));
    let (finished, done) = mpsc::channel();
    let mut handles = Vec::with_capacity(WAITERS);
    let mut threads = Vec::with_capacity(WAITERS);

    for _ in 0..WAITERS {
      let (handle, orders) = mpsc::channel::<Option<Cancel>>();
      let armed = Arc::clone(&armed);
      let finished = finished.clone();

      threads.push(thread::spawn(move || {
        while let Ok(Some(cancel)) = orders.recv() {
          armed.wait();
          cancel.wait();

          if finished.send(()).is_err() {
            return;
          }
        }
      }));
      handles.push(handle);
    }

    Self {
      handles,
      armed,
      done,
      threads,
    }
  }

  /// Hands every thread a fresh `Cancel` and returns it once each holds it (most are then inside `wait()`).
  fn arm(&self) -> Cancel {
    let cancel = Cancel::new();

    for handle in &self.handles {
      // A thread that is gone shows as a short count in `returned`.
      let _ = handle.send(Some(cancel.clone()));
    }

    self.armed.wait();

    cancel
  }

  /// Waits until every thread returned from `wait()`, and says how many did.
  fn returned(&self) -> usize {
    (0..WAITERS).take_while(|_| self.done.recv().is_ok()).count()
  }

  /// Stops and joins every thread.
  fn stop(self) {
    for handle in &self.handles {
      let _ = handle.send(None);
    }

    for thread in self.threads {
      let _ = thread.join();
    }
  }
}
