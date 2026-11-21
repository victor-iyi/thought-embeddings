//! The rows that measure one fold's views made through `View::prepare`, beside the same legs asked one after another:
//! whole-process rows for the largest resident size, a cold frame at another rate, and a prefetch before a cold
//! prepare on a slow tier. Only in the bench target: a process row's child is the bench executable, never the library's
//! test binary.
//!
//! Each row uses the fixture of the row it sits beside: the `cohort` of `legs/serial` (12 subjects) or of
//! `prefetch/36-recordings/slow-tier` (18, 4 in a quick run).

use std::time::Duration;

use the::ir::EventKind;
use the::store::testing::tier::Probe;
use the::store::{Cancel, DirTier, Outcome, Store};
use the::view::{Fit, Signal, View};

use super::baseline::{
  DATASET, PREFETCH_SUBJECTS, QUICK_PREFETCH_SUBJECTS, SUBJECTS, fixations, opened, serial_legs, size, split, written,
};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::reads::Reads;
use crate::suites::slow::{TIER_LATENCY, with_slow_tier};

/// The rate `resample/publish-overlap` reads the cohort's 500 Hz stream at.
const OTHER_RATE_HZ: f64 = 250.0;

/// The benchmarks `legs/serial/process`, `prepare/cold`, `resample/publish-overlap` and `prefetch+fit/slow-tier`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a dataset cannot be written, a view cannot be built or a result is not the one a row
/// must measure.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let prefetched = suite.sized(PREFETCH_SUBJECTS, QUICK_PREFETCH_SUBJECTS);
  let latency = suite.sized(TIER_LATENCY, Duration::ZERO);

  // `legs/serial`'s body and workload in a child process: the serial basis of `prepare/cold`'s largest resident size.
  suite.bench_process("legs/serial/process", |b| {
    let store = written(b, SUBJECTS)?;
    let reads = Reads::under(store.path())?;

    b.throughput_items(size(SUBJECTS).recordings() as u64);
    b.ops("read events", reads.counter());

    b.try_iter(|| serial_legs(&opened(&store)?))?;

    Reads::room()
  })?;

  // The same legs through `View::prepare`: three levels, the independent legs side by side.
  suite.bench_process("prepare/cold", |b| {
    let store = written(b, SUBJECTS)?;
    let reads = Reads::under(store.path())?;

    b.throughput_items(size(SUBJECTS).recordings() as u64);
    b.ops("read events", reads.counter());

    b.try_iter(|| {
      let view = opened(&store)?;
      let prepared = view.prepare(
        &fixations(),
        EventKind::Sentence,
        &split(),
        &Signal::default(),
        Some(0),
        Some(&Fit::zscore()),
      )?;

      let fitted = prepared
        .fitted
        .ok_or_else(|| BenchError::other("a fit was asked for"))?;

      check(fitted.outcome() == Outcome::Created, "the fit is computed")
    })?;

    Reads::room()
  })?;

  // A cold frame at another rate: every recording resampled, each publish overlapping the next recording's build.
  suite.bench("resample/publish-overlap", |b| {
    let store = written(b, SUBJECTS)?;
    let reads = Reads::under(store.path())?;

    b.throughput_items(size(SUBJECTS).recordings() as u64);
    b.ops("read events", reads.counter());

    let measured = b.try_iter_with_setup(
      || {
        let view = opened(&store)?;
        let epochs = view.epochs(&fixations())?;

        Ok((view, epochs))
      },
      |(view, epochs)| {
        let frame = view.frame(&epochs, &Signal::default().rate(OTHER_RATE_HZ))?;

        check(frame.rate_hz() == OTHER_RATE_HZ, "read at the other rate")?;

        Ok((frame, epochs, view))
      },
    );

    measured?;

    Reads::room()
  })?;

  prefetch_and_fit(suite, prefetched, latency)
}

/// `prefetch+fit/slow-tier`: a dataset only the slow tier holds, fetched ahead, then one fold prepared cold with a fit.
fn prefetch_and_fit(suite: &mut Suite, prefetched: usize, latency: Duration) -> Result<(), BenchError> {
  suite.bench_process("prefetch+fit/slow-tier", |b| {
    let scratch = b.scratch();
    let drive = scratch.dir()?;
    let writer = scratch.store()?;

    // Written on one machine with the tier behind it, so every recording reaches the tier.
    let seeding = Store::clone(&writer).with_remote(DirTier::open(drive.path())?);
    let index = cohort_on(&seeding, prefetched)?;

    let probe = Probe::new(latency);
    let reader = probe.clone();

    b.throughput_items(size(prefetched).recordings() as u64);
    b.ops("tier calls", move || reader.total());

    b.try_iter(|| {
      let (_local, store) = with_slow_tier(scratch, drive.path(), &probe)?;
      let view = View::of_index(&store, index)?;

      check(
        view.prefetch(&Cancel::new())?.iter().all(|&held| held),
        "every recording fetched ahead",
      )?;

      let prepared = view.prepare(
        &fixations(),
        EventKind::Sentence,
        &split(),
        &Signal::default(),
        Some(0),
        Some(&Fit::zscore()),
      )?;

      check(prepared.fitted.is_some(), "the fit is made")
    })
  })?;

  Ok(())
}

/// The cohort of `subjects` subjects written into `store`, pinned as [`DATASET`]; its index key.
fn cohort_on(store: &Store, subjects: usize) -> Result<the::store::Key, BenchError> {
  Ok(the::view::testing::cohort(store, DATASET, size(subjects))?)
}
