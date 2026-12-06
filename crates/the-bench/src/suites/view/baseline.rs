//! The rows that count what a view reads today: every leg in turn, a narrowed view, a fit in every fold of a leave-one-
//! subject-out split, and a dataset only the tier holds.
//!
//! Every row uses the sized `cohort` fixture of the view crate, so a row can have as many subjects as it needs: a
//! leave-one-subject-out split of twelve folds has twelve subjects.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use the::ir::EventKind;
use the::store::testing::tier::Probe;
use the::store::{Cancel, DirTier, GcOptions, Outcome, Store};
use the::view::testing::{CohortSize, cohort};
use the::view::{Epoch, Fit, Per, Protocol, Signal, Split, View};

use crate::error::{BenchError, check};
use crate::scratch::ScratchStore;
use crate::suite::Suite;
use crate::suites::reads::Reads;
use crate::suites::slow::{TIER_LATENCY, with_slow_tier};

// The cohort at its smallest size is tiny whatever the subjects, and with fewer subjects some folds train on the same
// epochs, so a fit of one is found as another's: a quick run keeps all twelve.
/// Subjects of the cohort of `legs/serial` and `fit/loso-12-folds/cold`: one fold for each.
pub(super) const SUBJECTS: usize = 12;

/// Subjects of the cohort of `open/narrowed`: the fewest a split takes.
const NARROWED_SUBJECTS: usize = 4;

/// Subjects of the cohort of `prefetch/36-recordings/slow-tier`: two recordings each.
pub(super) const PREFETCH_SUBJECTS: usize = 18;

/// The same in a quick run.
pub(super) const QUICK_PREFETCH_SUBJECTS: usize = 4;

/// The id of the dataset every row writes.
pub(super) const DATASET: &str = "cohort";

/// The cohort of `subjects` subjects at the fixture's smallest size otherwise.
pub(super) fn size(subjects: usize) -> CohortSize {
  CohortSize {
    subjects,
    ..CohortSize::SMALL
  }
}

/// The fixation epochs every row asks for.
pub(super) fn fixations() -> Epoch {
  Epoch::new(EventKind::Fixation, CohortSize::STREAM)
}

/// The sentence epochs: asking for them opens every recording of a view.
fn sentences() -> Epoch {
  Epoch::new(EventKind::Sentence, CohortSize::STREAM)
}

/// The split every row builds.
pub(super) fn split() -> Split {
  Split::new(Protocol::Loso, EventKind::Sentence)
}

// No pin reaches a view, so a collection that spares nothing for its age removes them all and leaves the dataset.
/// Removes every view from `store`.
pub(super) fn clear(store: &Store) -> Result<(), BenchError> {
  store.gc(GcOptions {
    apply: true,
    min_age: Duration::ZERO,
    ..GcOptions::default()
  })?;

  Ok(())
}

/// A scratch store holding a cohort of `subjects` subjects, pinned as [`DATASET`].
pub(super) fn written(b: &crate::measure::Bencher<'_>, subjects: usize) -> Result<ScratchStore, BenchError> {
  let store = b.scratch_store()?;

  cohort(&store, DATASET, size(subjects))?;

  Ok(store)
}

/// A view of the dataset with every recording open and no view built: what a leg starts from.
pub(super) fn opened(store: &Store) -> Result<View, BenchError> {
  clear(store)?;

  let view = View::open(store, DATASET)?;

  view.epochs(&sentences())?;

  Ok(view)
}

/// The legs of `legs/serial`, one after another: epochs, masks, split units and splits, frame, fold, fit.
///
/// # Errors
///
/// As the legs fail, and [`BenchError::Benchmark`] if the fit is found rather than computed.
pub(super) fn serial_legs(view: &View) -> Result<(), BenchError> {
  let epochs = view.epochs(&fixations())?;
  let masks = view.masks(&epochs, EventKind::Sentence)?;
  let splits = view.splits(&split())?;
  let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
  let fitted = frame.fit(&Fit::zscore())?;

  check(fitted.outcome() == Outcome::Created, "the fit is computed")
}

/// The benchmarks `legs/serial`, `open/narrowed`, `fit/loso-12-folds/cold` and `prefetch/36-recordings/slow-tier`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a dataset cannot be written, a view cannot be built or a result is not the one a row
/// must measure.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let prefetched = suite.sized(PREFETCH_SUBJECTS, QUICK_PREFETCH_SUBJECTS);
  let latency = suite.sized(TIER_LATENCY, Duration::ZERO);

  suite.bench("legs/serial", |b| {
    let store = written(b, SUBJECTS)?;
    let reads = Reads::under(store.path())?;

    b.throughput_items(size(SUBJECTS).recordings() as u64);
    b.ops("read events", reads.counter());

    // A row carries one count, so the read events stay its count; that the legs open no recording is checked.
    let measured = b.try_iter_with_setup(
      || opened(&store),
      |view| {
        let before = view.recording_opens();
        serial_legs(&view)?;

        check(
          view.recording_opens() == before,
          "the set-up opened every recording the legs read",
        )?;

        Ok(view)
      },
    );

    measured?;

    Reads::room()
  })?;

  suite.bench("open/narrowed", |b| {
    // The fewest subjects a split takes: a narrowed view of a larger cohort changes nothing about what is counted.
    let store = written(b, NARROWED_SUBJECTS)?;
    let opens = Arc::new(AtomicU64::new(0));
    let counted = Arc::clone(&opens);

    b.throughput_items(size(NARROWED_SUBJECTS).recordings() as u64 / 2);
    b.ops("recording opens", move || counted.load(Ordering::Relaxed));

    let measured = b.try_iter_with_setup(
      || {
        clear(&store)?;

        Ok(View::open(&store, DATASET)?.tasks(&["read"])?)
      },
      |view| {
        let epochs = view.epochs(&fixations())?;
        let masks = view.masks(&epochs, EventKind::Sentence)?;
        let splits = view.splits(&split())?;

        check(
          !masks.units().is_empty() && !splits.folds().is_empty(),
          "the narrowed view builds",
        )?;

        // Each recording of the index once, selected or not: 16 opens before one open per recording, 8 after.
        check(
          view.recording_opens() == size(NARROWED_SUBJECTS).recordings(),
          "each recording opened once",
        )?;

        opens.fetch_add(view.recording_opens() as u64, Ordering::Relaxed);

        Ok((splits, masks, epochs, view))
      },
    );

    measured?;

    Reads::room()
  })?;

  suite.bench("fit/loso-12-folds/cold", |b| {
    let store = written(b, SUBJECTS)?;
    let reads = Reads::under(store.path())?;

    b.ops("read events", reads.counter());

    let per_subject = Fit::zscore().per_of(Per::Subject);

    b.throughput_items(SUBJECTS as u64);
    let measured = b.try_iter_with_setup(
      || {
        let view = opened(&store)?;
        let epochs = view.epochs(&fixations())?;
        let masks = view.masks(&epochs, EventKind::Sentence)?;
        let splits = view.splits(&split())?;
        let frame = view.frame(&epochs, &Signal::default())?;

        Ok((view, frame, masks, splits))
      },
      |(view, frame, masks, splits)| {
        check(splits.folds().len() == SUBJECTS, "one fold for each subject")?;

        for fold in 0..splits.folds().len() {
          let fitted = frame.clone().fold(&masks, &splits, fold)?.fit(&per_subject)?;

          check(fitted.outcome() == Outcome::Created, "each fold's fit is computed")?;
        }

        Ok((frame, masks, splits, view))
      },
    );

    measured?;

    Reads::room()
  })?;

  prefetch(suite, prefetched, latency)
}

/// `prefetch/36-recordings/slow-tier`: the recordings of a dataset that only the tier holds, fetched ahead with
/// `View::prefetch` and then opened one by one.
fn prefetch(suite: &mut Suite, prefetched: usize, latency: Duration) -> Result<(), BenchError> {
  suite.bench("prefetch/36-recordings/slow-tier", |b| {
    let scratch = b.scratch();
    let drive = scratch.dir()?;
    let writer = scratch.store()?;

    // Written on one machine with the tier behind it, so every recording reaches the tier.
    let seeding = Store::clone(&writer).with_remote(DirTier::open(drive.path())?);
    let index = cohort(&seeding, DATASET, size(prefetched))?;

    let probe = Probe::new(latency);
    let reader = probe.clone();

    b.throughput_items(size(prefetched).recordings() as u64);
    b.ops("tier calls", move || reader.total());

    b.try_iter_with_setup(
      || {
        let (local, store) = with_slow_tier(scratch, drive.path(), &probe)?;
        let view = View::of_index(&store, index)?;

        Ok((local, store, view))
      },
      |(local, store, view)| {
        let fetched = view.prefetch(&Cancel::new())?;

        check(fetched.iter().all(|&held| held), "every recording fetched ahead")?;

        let mut opened = 0;

        for entry in view.recordings() {
          view.dataset().recording(&store, entry)?;

          opened += 1;
        }

        check(
          opened == size(prefetched).recordings(),
          "every recording opens from the tier",
        )?;

        Ok((local, store, view))
      },
    )
  })?;

  Ok(())
}

#[cfg(test)]
mod tests;
