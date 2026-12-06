//! The row that counts a per-subject z-score over every fold of a leave-one-subject-out split, when each subject's
//! sums are stored once and shared by the folds that train on it.
//!
//! It runs the same workload as `fit/loso-12-folds/cold`, which stays as it is: the cohort of twelve subjects, its
//! fixation epochs, a split over sentences, and `Fit::zscore().per_of(Per::Subject)` in each fold, into a store with
//! no fits and no partials.

use std::collections::BTreeSet;

use the::ir::EventKind;
use the::store::Outcome;
use the::view::{Fit, Per, Role, Signal};

use super::baseline::{SUBJECTS, fixations, opened, split, written};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::reads::Reads;

/// Distinct training epochs over the twelve folds: each is summed once, however many folds train on it.
const SUMMED: u64 = 576;

/// The benchmark `fit/loso-12-folds/cold/zscore-subject`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the dataset cannot be written, a view cannot be built, a fit is found rather than
/// computed, or the folds do not train on [`SUMMED`] distinct epochs.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("fit/loso-12-folds/cold/zscore-subject", |b| {
    let store = written(b, SUBJECTS)?;
    let reads = Reads::under(store.path())?;

    b.ops("read events", reads.counter());
    b.throughput_items(SUMMED);

    let per_subject = Fit::zscore().per_of(Per::Subject);

    let measured = b.try_iter_with_setup(
      || {
        // The set-up removes every view, so no fit and no partial is left from the iteration before.
        let view = opened(&store)?;
        let epochs = view.epochs(&fixations())?;
        let masks = view.masks(&epochs, EventKind::Sentence)?;
        let splits = view.splits(&split())?;
        let frame = view.frame(&epochs, &Signal::default())?;

        Ok((view, frame, masks, splits))
      },
      |(view, frame, masks, splits)| {
        check(splits.folds().len() == SUBJECTS, "one fold for each subject")?;

        let mut trained = BTreeSet::new();

        for fold in 0..splits.folds().len() {
          let folded = frame.clone().fold(&masks, &splits, fold)?;
          let fitted = folded.fit(&per_subject)?;

          check(fitted.outcome() == Outcome::Created, "each fold's fit is computed")?;
          trained.extend(folded.role(Role::Train).iter().copied());
        }

        check(trained.len() as u64 == SUMMED, "the folds train on the epochs counted")?;

        Ok((frame, masks, splits, view))
      },
    );

    measured?;

    Reads::room()
  })
}
