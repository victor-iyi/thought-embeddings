//! The rows that count what reading a run costs today: a chain walked on a slow tier, a reader opened on disk with and
//! without its system samples, and a seal of a long stretch.

use std::cell::RefCell;

use the::runs::event::Why;
use the::runs::probe::SystemSample;
use the::runs::testing::{Attempt, EPOCH, Synthetic, run};
use the::runs::{ReadOptions, RunReader};
use the::store::testing::tier::Probe;
use the::store::{DirTier, Store};

use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::reads::Reads;
use crate::suites::slow::{TIER_LATENCY, with_slow_tier};

/// Segments of the runs of `chain/walk` and `reader/open`.
const SEGMENTS: u64 = 64;

/// The same in a quick run.
const QUICK_SEGMENTS: u64 = 4;

/// Units of each of those segments.
const UNITS: u64 = 2;

/// Scalar lines of the stretch `seal/compress` seals.
const SEAL_LINES: u64 = 100_000;

/// The same in a quick run.
const QUICK_SEAL_LINES: u64 = 1_000;

/// A synthetic run whose seed is `seed`, with `segments` segments.
fn spec(seed: u64, segments: u64) -> Synthetic {
  Synthetic {
    seed,
    segments,
    units: UNITS,
    ..Synthetic::default()
  }
}

/// The benchmarks `chain/walk/64-segments/slow-tier`, `reader/open`, `reader/open/no-system` and `seal/compress`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run cannot be written, uploaded, read or sealed.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let segments = suite.sized(SEGMENTS, QUICK_SEGMENTS);
  let lines = suite.sized(SEAL_LINES, QUICK_SEAL_LINES);
  let latency = suite.sized(TIER_LATENCY, std::time::Duration::ZERO);

  suite.bench("chain/walk/64-segments/slow-tier", |b| {
    let scratch = b.scratch();
    let drive = scratch.dir()?;
    let writer = scratch.store()?;

    // Written on one machine and uploaded whole: the reader's store holds none of it.
    let key = run(&writer, &spec(20, segments)).map_err(BenchError::other)?;
    let uploader = Store::clone(&writer).with_remote(DirTier::open(drive.path())?);

    check(uploader.push()? > 0, "the run's artifacts reach the tier")?;

    let probe = Probe::new(latency);
    let reader = probe.clone();

    b.throughput_items(segments);
    b.ops("tier calls", move || reader.total());

    b.try_iter_with_setup(
      || with_slow_tier(scratch, drive.path(), &probe),
      |(local, store)| {
        let reader = the::runs::open(&store, &key.to_hex()).map_err(BenchError::other)?;

        check(!reader.lines().is_empty(), "the run reads from the tier alone")?;

        Ok((local, reader))
      },
    )
  })?;

  suite.bench("reader/open", |b| {
    let outer = b.scratch_dir()?;
    let store = Store::open(outer.path().join("store"))?;
    let mut attempt = Attempt::start(&store, &spec(21, segments)).map_err(BenchError::other)?;

    for index in 0..segments {
      attempt.work(UNITS).map_err(BenchError::other)?;

      attempt
        .sample(&SystemSample {
          t: 1_700_000_000.0 + f64::from(u32::try_from(index).unwrap_or(0)),
          cpu: Some(0.5),
          ram: Some([1 << 30, 8 << 30]),
          ..SystemSample::default()
        })
        .map_err(BenchError::other)?;

      attempt.seal(Why::Cadence).map_err(BenchError::other)?;
    }

    let key = attempt.run();
    let first = RunReader::open(&store, &key, EPOCH).map_err(BenchError::other)?;

    check(
      first.lines().len() as u64 >= segments * UNITS,
      "the reader holds every line",
    )?;
    check(
      first.system().len() as u64 == segments,
      "the reader holds every system sample",
    )?;

    let reads = Reads::under(outer.path())?;

    b.throughput_items(segments);
    b.ops("read events", reads.counter());

    b.try_iter(|| {
      let reader = RunReader::open(&store, &key, EPOCH).map_err(BenchError::other)?;

      check(
        reader.lines().len() == first.lines().len(),
        "the same run reads as the same lines",
      )?;

      Ok(reader)
    })?;

    Reads::room()
  })?;

  without_system(suite, segments)?;

  suite.bench("seal/compress", |b| {
    let store = b.scratch_store()?;
    let attempt = RefCell::new(Attempt::start(&store, &spec(22, 1)).map_err(BenchError::other)?);

    b.throughput_items(lines);
    b.samples(5);

    b.try_iter_with_setup(
      || attempt.borrow_mut().work(lines).map_err(BenchError::other),
      |()| {
        let mut attempt = attempt.borrow_mut();

        attempt.seal(Why::Cadence).map_err(BenchError::other)?;

        Ok(attempt.last_seq())
      },
    )
  })?;

  suite.note(format!(
    "runs: chain/walk opens a run of {segments} sealed segments held only by the tier; reader/open reads a local run \
     of {segments} segments with {segments} system samples, and reader/open/no-system the same run without them; \
     seal/compress seals a stretch of {lines} scalar lines"
  ));

  Ok(())
}

/// `reader/open/no-system`: a reader opened on the same kind of local run with `ReadOptions { system: false }`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the run cannot be written or read, or the reader holds a system sample.
fn without_system(suite: &mut Suite, segments: u64) -> Result<(), BenchError> {
  suite.bench("reader/open/no-system", |b| {
    let outer = b.scratch_dir()?;
    let store = Store::open(outer.path().join("store"))?;
    let mut attempt = Attempt::start(&store, &spec(23, segments)).map_err(BenchError::other)?;

    for index in 0..segments {
      attempt.work(UNITS).map_err(BenchError::other)?;

      attempt
        .sample(&SystemSample {
          t: 1_700_000_000.0 + f64::from(u32::try_from(index).unwrap_or(0)),
          cpu: Some(0.5),
          ram: Some([1 << 30, 8 << 30]),
          ..SystemSample::default()
        })
        .map_err(BenchError::other)?;

      attempt.seal(Why::Cadence).map_err(BenchError::other)?;
    }

    let key = attempt.run();
    let options = ReadOptions { system: false };
    let first = RunReader::open_with(&store, &key, EPOCH, options).map_err(BenchError::other)?;

    check(
      first.lines().len() as u64 >= segments * UNITS,
      "the reader holds every line",
    )?;
    check(first.system().is_empty(), "the reader holds no system sample")?;

    let reads = Reads::under(outer.path())?;

    b.throughput_items(segments);
    b.ops("read events", reads.counter());

    b.try_iter(|| {
      let reader = RunReader::open_with(&store, &key, EPOCH, options).map_err(BenchError::other)?;

      check(
        reader.lines().len() == first.lines().len(),
        "the same run reads as the same lines",
      )?;

      Ok(reader)
    })?;

    Reads::room()
  })
}

#[cfg(test)]
mod tests;
