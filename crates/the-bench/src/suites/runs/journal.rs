//! The journal, the segment and the reader: lines appended to a live run, sealed into a segment, and read back merged.

use std::cell::RefCell;

use the::runs::RunReader;
use the::runs::event::Why;
use the::runs::testing::{Attempt, EPOCH, Synthetic};

use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Lines one `journal/append` or `segment/seal` iteration writes, and the units of each segment of `reader/merge`.
const LINES: u64 = 1_000;

/// The same in a quick run.
const QUICK_LINES: u64 = 25;

/// Segments the run of `reader/merge` has sealed, besides its live stretch.
const SEGMENTS: u64 = 20;

/// The same in a quick run.
const QUICK_SEGMENTS: u64 = 3;

/// Segments the run of `reader/segments` has sealed: many short ones, so the time is the segments' count.
const MANY_SEGMENTS: u64 = 200;

/// The same in a quick run.
const QUICK_MANY_SEGMENTS: u64 = 6;

/// Units of each segment of `reader/segments`.
const SHORT_LINES: u64 = 50;

/// The same in a quick run.
const QUICK_SHORT_LINES: u64 = 5;

/// The error of a synthetic run's writers, as a benchmark's.
fn runs(error: the::runs::RunsError) -> BenchError {
  BenchError::other(error)
}

/// A synthetic run whose seed is `seed`, so no two benchmarks of the suite share a run.
fn spec(seed: u64) -> Synthetic {
  Synthetic {
    seed,
    ..Synthetic::default()
  }
}

/// The benchmarks `journal/append`, `segment/seal`, `reader/merge` and `reader/segments`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run cannot be started, written, sealed or read.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let lines = suite.sized(LINES, QUICK_LINES);
  let segments = suite.sized(SEGMENTS, QUICK_SEGMENTS);
  let many = suite.sized(MANY_SEGMENTS, QUICK_MANY_SEGMENTS);
  let short = suite.sized(SHORT_LINES, QUICK_SHORT_LINES);
  let mut notes = Vec::new();

  suite.bench("journal/append", |b| {
    let store = b.scratch_store()?;
    let mut attempt = Attempt::start(&store, &spec(1)).map_err(runs)?;

    b.throughput_items(lines);

    b.try_iter(|| {
      attempt.work(lines).map_err(runs)?;

      Ok(attempt.last_seq())
    })
  })?;

  suite.bench("segment/seal", |b| {
    let store = b.scratch_store()?;
    let attempt = RefCell::new(Attempt::start(&store, &spec(2)).map_err(runs)?);

    b.throughput_items(lines);

    b.try_iter_with_setup(
      || attempt.borrow_mut().work(lines).map_err(runs),
      |()| {
        let mut attempt = attempt.borrow_mut();

        attempt.seal(Why::Cadence).map_err(runs)?;

        Ok(attempt.last_seq())
      },
    )
  })?;

  suite.bench("reader/merge", |b| {
    let store = b.scratch_store()?;
    let mut attempt = Attempt::start(&store, &spec(3)).map_err(runs)?;

    for _ in 0..segments {
      attempt.work(lines).map_err(runs)?;
      attempt.seal(Why::Cadence).map_err(runs)?;
    }

    // The newest stretch is never sealed: the reader merges it with the segments by sequence number.
    attempt.work(lines).map_err(runs)?;

    let run = attempt.run();
    let written = (segments + 1) * lines;
    let first = RunReader::open(&store, &run, EPOCH).map_err(runs)?;

    check(
      first.lines().len() as u64 >= written,
      "the reader holds every line the run wrote",
    )?;

    check(
      first
        .lines()
        .windows(2)
        .all(|pair| pair[0].line.seq <= pair[1].line.seq),
      "the lines come in sequence order, a line another attempt did again beside its twin",
    )?;

    b.throughput_items(first.lines().len() as u64);

    notes.push(format!(
      "runs: reader/merge reads {} lines of {} sealed segments and a live stretch of {lines} lines",
      first.lines().len(),
      segments
    ));

    b.try_iter(|| {
      let reader = RunReader::open(&store, &run, EPOCH).map_err(runs)?;

      check(
        reader.lines().len() == first.lines().len(),
        "the same run reads as the same lines",
      )?;

      Ok(reader)
    })
  })?;

  notes.push(segments_row(suite, many, short)?);

  for line in notes {
    suite.note(line);
  }

  Ok(())
}

/// The benchmark `reader/segments`: a run of `many` sealed segments of `short` units each, opened; its note.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the run cannot be started, written, sealed or read.
fn segments_row(suite: &mut Suite, many: u64, short: u64) -> Result<String, BenchError> {
  let mut note = String::new();

  suite.bench("reader/segments", |b| {
    let store = b.scratch_store()?;
    let mut attempt = Attempt::start(&store, &spec(4)).map_err(runs)?;

    for _ in 0..many {
      attempt.work(short).map_err(runs)?;
      attempt.seal(Why::Cadence).map_err(runs)?;
    }

    let run = attempt.run();
    let first = RunReader::open(&store, &run, EPOCH).map_err(runs)?;

    check(
      first.lines().len() as u64 >= many * short,
      "the reader holds every line the segments sealed",
    )?;

    b.throughput_items(many);

    note = format!(
      "runs: reader/segments opens a run of {many} sealed segments of {short} units each ({} lines)",
      first.lines().len()
    );

    b.try_iter(|| {
      let reader = RunReader::open(&store, &run, EPOCH).map_err(runs)?;

      check(
        reader
          .lines()
          .iter()
          .map(|read| (read.line.seq, read.source, read.attempt))
          .eq(
            first
              .lines()
              .iter()
              .map(|read| (read.line.seq, read.source, read.attempt)),
          ),
        "the same run reads as the same lines, in the same order",
      )?;

      Ok(reader)
    })
  })?;

  Ok(note)
}
