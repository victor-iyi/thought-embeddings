//! The `io` suite: the async runtime and its bridges to blocking threads.
//!
//! | Benchmarks | What one iteration does |
//! |---|---|
//! | `io/first-use` | the first `block_on(async {})` of a process, the runtime's build included; in a child process (only in the bench target) |
//! | `io/block-on/empty` | `block_on(async {})` on a built runtime |
//! | `io/compute-bridge/roundtrip` | `block_on(compute(None, .., \|_\| 1))`: to the runtime, to rayon and back |
//! | `io/ordered/1000x-limit-16` | `ordered` over 1000 ready futures, 16 at once |
//! | `io/flight/64-callers` | 64 callers of `Flight::run` on one key: one build |
//! | `io/lane/leaf-16-copies` | 16 file copies as `blocking(Lane::Leaf)` jobs under `ordered` |
//! | `io/permits/mixed-call` | blocking (call lane) and async acquirers on one count of permits |
//!
//! Each benchmark asserts what must hold whatever the timing: one runtime built, the peak in flight, one build per
//! flight, the peak of permit holders.

use std::future::{Future, poll_fn};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::Poll;

#[cfg(all(feature = "fixtures", not(test)))]
use the::io::runtimes_built;
use the::io::{Flight, IoError, block_on, blocking, compute, ordered, runtime};
use the::store::Cancel;
use the::store::io::{Lane, Permits};

use crate::error::{BenchError, check};
use crate::suite::Suite;

/// The futures `ordered/*` runs.
const ORDERED: usize = 1000;

/// The futures in flight at once in `ordered/*`, and the copies of `lane/*`.
const WIDE: usize = 16;

/// The callers of `flight/*`.
const CALLERS: usize = 64;

/// The bytes of each file `lane/*` copies, in a full run and in a quick one.
const COPY_BYTES: (usize, usize) = (1 << 20, 4 << 10);

/// The permits `permits/*` shares.
const PERMITS: usize = 2;

/// The blocking acquirers, and the async ones, of `permits/*`.
const ACQUIRERS: usize = 8;

/// The count `permits/*` shares, kept apart from every other.
static MIXED: Permits = Permits::new(PERMITS);

/// Why a copy of `lane/*` failed.
#[derive(Debug, thiserror::Error)]
enum CopyError {
  /// The bridge.
  #[error(transparent)]
  Io(#[from] IoError),
  /// The copy itself.
  #[error(transparent)]
  File(#[from] std::io::Error),
}

/// `count` as a limit of futures in flight.
fn limit(count: usize) -> Result<NonZeroUsize, BenchError> {
  NonZeroUsize::new(count).ok_or_else(|| BenchError::other("a limit of zero"))
}

/// `block_on`, its error as the suite's.
fn wait<F>(future: F) -> Result<F::Output, BenchError>
where
  F: Future + Send + 'static,
  F::Output: Send,
{
  block_on(future, &Cancel::new()).map_err(BenchError::other)
}

/// Runs the io suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails: a bridge refuses, or what must hold does not (two runtimes, two
/// builds of one flight, a peak above its bound).
pub fn io(suite: &mut Suite) -> Result<(), BenchError> {
  // A process benchmark starts its own executable again as a child. Only a bench target can be that child: the
  // library's unit-test executable is libtest's, and `the` (which links this crate without `fixtures`) parses its own
  // command line. So the row runs in the bench target, which `cargo test --benches` runs in quick mode.
  #[cfg(all(feature = "fixtures", not(test)))]
  first_use(suite)?;

  suite.bench("io/block-on/empty", |b| {
    let _ = runtime();

    b.try_iter(|| wait(async {}))
  })?;

  suite.bench("io/compute-bridge/roundtrip", |b| {
    b.try_iter(|| {
      let one = wait(compute(None, &Cancel::new(), |_| 1_u32))?.map_err(BenchError::other)?;

      check(one == 1, "the work's value comes back")
    })
  })?;

  suite.bench("io/ordered/1000x-limit-16", |b| {
    let limit = limit(WIDE)?;

    b.throughput_items(ORDERED as u64);
    b.try_iter(|| {
      let inside = Arc::new(AtomicUsize::new(0));
      let peak = Arc::new(AtomicUsize::new(0));
      let (counted, highest) = (Arc::clone(&inside), Arc::clone(&peak));

      // A future is in flight from its start to its end, so ready futures still overlap up to the limit.
      let all = ordered(ORDERED, limit, Cancel::new(), move |i, _| {
        let now = counted.fetch_add(1, Ordering::SeqCst) + 1;
        highest.fetch_max(now, Ordering::SeqCst);

        let counted = Arc::clone(&counted);

        async move {
          counted.fetch_sub(1, Ordering::SeqCst);

          Ok::<_, IoError>(i)
        }
      });

      let values = wait(all)?.map_err(BenchError::other)?;

      check(values.len() == ORDERED, "every value, by index")?;
      check(peak.load(Ordering::SeqCst) == WIDE, "the peak in flight is the limit")
    })
  })?;

  shared(suite)
}

/// The row `io/first-use`, in a child process: the first `block_on` of a process builds the runtime.
#[cfg(all(feature = "fixtures", not(test)))]
fn first_use(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench_process("io/first-use", |b| {
    let mut first = true;

    b.try_iter(|| {
      wait(async {})?;

      if first {
        check(runtimes_built() == 1, "one runtime built by the first use")?;
        first = false;
      }

      Ok(())
    })
  })
}

/// The rows where many callers share one thing: a flight, a lane.
fn shared(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("io/flight/64-callers", |b| {
    let limit = limit(CALLERS)?;

    b.try_iter(|| {
      let flight = Arc::new(Flight::<u8, u32>::new());
      let builds = Arc::new(AtomicUsize::new(0));
      let joined = Arc::new(AtomicUsize::new(0));
      let release = Cancel::new();
      let counted = Arc::clone(&builds);

      let callers = ordered(CALLERS, limit, Cancel::new(), move |_, cancel| {
        let (flight, builds, joined, release) = (
          Arc::clone(&flight),
          Arc::clone(&builds),
          Arc::clone(&joined),
          release.clone(),
        );

        async move {
          let work = {
            let release = release.clone();

            move |_| async move {
              builds.fetch_add(1, Ordering::SeqCst);
              release.cancelled().await;

              7
            }
          };
          let mut run = pin!(flight.run(0, &cancel, work));

          // Joined once polled: the last caller to join lets the one build end.
          if let Poll::Ready(value) = poll_fn(|context| Poll::Ready(run.as_mut().poll(context))).await {
            return value;
          }

          if joined.fetch_add(1, Ordering::SeqCst) + 1 == CALLERS {
            release.cancel();
          }

          run.await
        }
      });

      let values = wait(callers)?.map_err(BenchError::other)?;

      check(
        values.iter().all(|value| *value == 7),
        "every caller gets the one value",
      )?;
      check(counted.load(Ordering::SeqCst) == 1, "one build for every caller")
    })
  })?;

  let copy_bytes = suite.sized(COPY_BYTES.0, COPY_BYTES.1);

  suite.bench("io/lane/leaf-16-copies", |b| {
    let dir = b.scratch_dir()?;
    let bytes = vec![7_u8; copy_bytes];
    let sources: Vec<PathBuf> = (0..WIDE).map(|i| dir.path().join(format!("source-{i}"))).collect();

    for source in &sources {
      std::fs::write(source, &bytes).map_err(BenchError::other)?;
    }

    let sources = Arc::new(sources);
    let target = Arc::new(dir.path().to_owned());
    let limit = limit(WIDE)?;

    b.throughput_bytes((WIDE * bytes.len()) as u64);
    b.try_iter(|| {
      let (sources, target) = (Arc::clone(&sources), Arc::clone(&target));

      let copies = ordered(WIDE, limit, Cancel::new(), move |i, cancel| {
        let source = sources[i].clone();
        let copy = target.join(format!("copy-{i}"));

        async move { Ok::<_, CopyError>(blocking(Lane::Leaf, &cancel, move |_| std::fs::copy(source, copy)).await??) }
      });

      let written = wait(copies)?.map_err(BenchError::other)?;

      check(written.len() == WIDE, "every file copied")
    })
  })?;

  permits(suite)
}

/// The row `io/permits/mixed-call`: blocking acquirers on the call lane and async ones on one count.
fn permits(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("io/permits/mixed-call", |b| {
    b.try_iter(|| {
      let inside = Arc::new(AtomicUsize::new(0));
      let peak = Arc::new(AtomicUsize::new(0));
      let lost = Arc::new(AtomicBool::new(false));
      let enter = |inside: &AtomicUsize, peak: &AtomicUsize| {
        let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
        peak.fetch_max(now, Ordering::SeqCst);
      };

      // Every permit held here first, so the waiters below meet a full count and the peak reaches it.
      let held: Vec<_> = (0..PERMITS).map(|_| MIXED.acquire_blocking()).collect();
      (0..PERMITS).for_each(|_| enter(&inside, &peak));

      let cancel = Cancel::new();
      let blocked: Vec<_> = (0..ACQUIRERS)
        .map(|_| {
          let (inside, peak) = (Arc::clone(&inside), Arc::clone(&peak));

          // The call lane: a leaf job waits on nothing but a HASH permit.
          blocking(Lane::Call, &cancel, move |_| {
            let permit = MIXED.acquire_blocking();
            enter(&inside, &peak);
            inside.fetch_sub(1, Ordering::SeqCst);
            drop(permit);
          })
        })
        .collect();
      let awaited: Vec<_> = (0..ACQUIRERS)
        .map(|_| {
          let (inside, peak) = (Arc::clone(&inside), Arc::clone(&peak));

          runtime().spawn(async move {
            let permit = MIXED.acquire().await;
            enter(&inside, &peak);
            inside.fetch_sub(1, Ordering::SeqCst);
            drop(permit);
          })
        })
        .collect();

      inside.fetch_sub(PERMITS, Ordering::SeqCst);
      drop(held);

      for job in blocked {
        if wait(job)?.is_err() {
          lost.store(true, Ordering::SeqCst);
        }
      }

      for task in awaited {
        if wait(task)?.is_err() {
          lost.store(true, Ordering::SeqCst);
        }
      }

      check(!lost.load(Ordering::SeqCst), "every acquirer got its permit")?;
      check(
        peak.load(Ordering::SeqCst) == PERMITS,
        "the peak of holders is the count",
      )
    })
  })
}
