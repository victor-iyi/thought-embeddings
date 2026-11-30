//! The rows that count a pooled fit over every fold of a leave-one-subject-out split (a z-score and a Euclidean
//! alignment, each pooled over the training and validation epochs of each of twelve folds), and an alignment over a
//! montage wide enough that its covariance is the cost.
//!
//! The pooled rows run the workload of `fit/loso-12-folds/cold` (the cohort of twelve subjects, its fixation epochs, a
//! split over sentences, into a store with no fits and no partials) with a pooled fit in place of the per-subject one,
//! at the cohort's smallest size and again at a reading dataset's size on 105 channels.

use the::ir::EventKind;
use the::store::Outcome;
use the::view::testing::{CohortSize, cohort};
use the::view::{Fit, Per, Role, Signal, Transform};

use super::baseline::{DATASET, SUBJECTS, fixations, opened, size, split};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::reads::Reads;

/// The cohort of `fit/euclidean/build/128-channels`: four subjects, each epoch 128 channels wide.
const WIDE: CohortSize = CohortSize {
  subjects: 4,
  sentences: 8,
  words: 10,
  channels: 128,
};

// Twelve readers of 40 sentences of ten words in each task, on 105 channels: a montage, a subject count and epochs per
// subject of the order a reading dataset holds.
/// The cohort of the `.../105-channels` rows.
const ZUCO: CohortSize = CohortSize {
  subjects: SUBJECTS,
  sentences: 40,
  words: 10,
  channels: 105,
};

/// The benchmarks `fit/loso-12-folds/cold/{zscore,euclidean}-pool`, the same at 105 channels
/// (`.../105-channels`), and `fit/euclidean/build/128-channels`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the dataset cannot be written, a view cannot be built, or a fit is found rather than
/// computed.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let roles = [Role::Train, Role::Validation];

  let rows = [
    ("zscore-pool", Transform::ZScore, size(SUBJECTS)),
    (
      "euclidean-pool",
      Transform::Euclidean { shrinkage: 0.0 },
      size(SUBJECTS),
    ),
    ("zscore-pool/105-channels", Transform::ZScore, ZUCO),
    (
      "euclidean-pool/105-channels",
      Transform::Euclidean { shrinkage: 0.0 },
      ZUCO,
    ),
  ];

  for (name, transform, cohort_size) in rows {
    suite.bench(&format!("fit/loso-12-folds/cold/{name}"), |b| {
      let store = b.scratch_store()?;
      cohort(&store, DATASET, cohort_size)?;

      let reads = Reads::under(store.path())?;

      b.ops("read events", reads.counter());
      b.throughput_items(SUBJECTS as u64);

      let pooled = Fit::new(transform, &roles, Per::Pool);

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

          for fold in 0..splits.folds().len() {
            let fitted = frame.clone().fold(&masks, &splits, fold)?.fit(&pooled)?;

            check(fitted.outcome() == Outcome::Created, "each fold's fit is computed")?;
          }

          Ok((frame, masks, splits, view))
        },
      );

      measured?;

      Reads::room()
    })?;
  }

  suite.bench("fit/euclidean/build/128-channels", |b| {
    let store = b.scratch_store()?;
    cohort(&store, DATASET, WIDE)?;

    b.throughput_items(WIDE.subjects as u64);

    let aligned = Fit::euclidean(0.0);

    b.try_iter_with_setup(
      || {
        let view = opened(&store)?;
        let epochs = view.epochs(&fixations())?;
        let masks = view.masks(&epochs, EventKind::Sentence)?;
        let splits = view.splits(&split())?;
        let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;

        Ok((view, frame))
      },
      |(view, frame)| {
        let fitted = frame.fit(&aligned)?;

        check(fitted.outcome() == Outcome::Created, "the fit is computed")?;

        Ok((fitted, frame, view))
      },
    )
  })
}
