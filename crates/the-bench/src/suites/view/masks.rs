//! The NaN scan and the masks: each built, and found again.
//!
//! The NaN scan reads every sample of a stream once and keeps where the NaN runs are. It is the one view that reads
//! samples, so its rate is a byte rate. The masks say, for every word, whether it was looked at and whether it has an
//! epoch, and for every epoch, which of its samples are NaN. They take that from the scan, and read no sample
//! themselves.

use the::ir::EventKind;
use the::store::Outcome;
use the::view::{MaskReport, Masks, Nan};

use super::dataset::{Readers, STREAM, Shape};
use super::epochs::fixations;
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::lazily;

/// What the masks of a dataset count, summed over its recordings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counted {
  /// Words.
  words: u64,
  /// Words that were looked at.
  fixated: u64,
  /// Words with at least one epoch.
  with_samples: u64,
  /// NaN samples inside the epochs.
  nan: u64,
}

impl Counted {
  /// What the masks of the dataset of `shape` must count, over the epochs of every fixation.
  fn expected(shape: Shape) -> Self {
    Self {
      words: shape.words_read() as u64,
      fixated: shape.fixated_words() as u64,
      with_samples: shape.fixated_words() as u64,
      nan: shape.nan_samples_in_fixations(),
    }
  }

  /// What `masks` count.
  fn of(masks: &Masks) -> Self {
    let reports = masks.reports();
    let sum = |count: fn(&MaskReport) -> u64| -> u64 { reports.iter().map(|&report| count(report)).sum() };

    Self {
      words: sum(|report| report.units),
      fixated: sum(|report| report.fixated.unwrap_or(0)),
      with_samples: sum(|report| report.with_samples),
      nan: sum(|report| report.nan),
    }
  }
}

/// The NaN runs and the NaN samples that `nan` found, over every recording.
fn found(nan: &Nan) -> (u64, u64) {
  let reports = nan.reports();

  (
    reports.iter().map(|report| report.runs).sum(),
    reports.iter().map(|report| report.nan).sum(),
  )
}

/// The NaN scan and mask benchmarks: `nan/*` and `masks/*`.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape, readers: &mut Option<Readers>) -> Result<(), BenchError> {
  let every_nan = (shape.nan_runs(), shape.nan_samples());

  suite.bench("nan/build", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    b.throughput_bytes(shape.sample_bytes());

    b.try_iter_with_setup(
      || readers.fresh(),
      |view| {
        let nan = view.nan(STREAM)?;

        check(
          nan.outcome() == Outcome::Created && found(&nan) == every_nan,
          "the stream is scanned, and every NaN run is found",
        )?;

        // Returned, so the table is unmapped after the clock has stopped.
        Ok((nan, view))
      },
    )
  })?;

  suite.bench("nan/hit", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    let view = readers.opened()?;
    let first = view.nan(STREAM)?;

    b.throughput_items(shape.nan_runs());

    b.try_iter(|| {
      let again = view.nan(STREAM)?;

      check(
        again.outcome() == Outcome::Hit && again.key() == first.key() && found(&again) == every_nan,
        "the scan is found, not made again",
      )?;

      Ok(again)
    })
  })?;

  let epochs = shape.fixations() as u64;
  let expected = Counted::expected(shape);

  suite.bench("masks/build", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    b.throughput_items(epochs);

    b.try_iter_with_setup(
      || {
        // What the masks are made from is there before the clock starts: the epochs and the NaN scan.
        let view = readers.fresh()?;
        let epochs = view.epochs(&fixations())?;
        view.nan(STREAM)?;

        Ok((view, epochs))
      },
      |(view, epochs)| {
        let masks = view.masks(&epochs, EventKind::Word)?;

        check(
          masks.outcome() == Outcome::Created && Counted::of(&masks) == expected,
          "the masks are built, and count what the dataset holds",
        )?;

        Ok((masks, epochs, view))
      },
    )
  })?;

  suite.bench("masks/hit", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    let view = readers.opened()?;
    let over = view.epochs(&fixations())?;
    let first = view.masks(&over, EventKind::Word)?;

    b.throughput_items(epochs);

    b.try_iter(|| {
      let again = view.masks(&over, EventKind::Word)?;

      check(
        again.outcome() == Outcome::Hit && again.key() == first.key() && Counted::of(&again) == expected,
        "the masks are found, not built again",
      )?;

      Ok(again)
    })
  })
}
