//! Splits: the table of sentences they place, and one split per protocol, each built and found again.
//!
//! A split says which sentences train, validate and test in each fold. Every protocol holds one subject out per
//! fold. A split is made from a table of every sentence of the dataset: who read it, in which task, and what its
//! text is. That table is built once and shared by every split, so it is the larger part of the first split's work.
//! A split reads no sample.

use the::ir::EventKind;
use the::store::Outcome;
use the::view::{Protocol, Split, Splits};

use super::dataset::{Readers, Shape, TASKS};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::lazily;

/// The share of a held-out subject's sentences that a protocol sets aside, in percent.
const SHARE: u8 = 20;

// A split with another seed is another artifact over the same table of sentences. Set-up builds one, so the table
// is in the store and in the view before the clock starts, and the benchmark's own split is still new.
/// The seed of the split that set-up builds first. The benchmarks split with seed 0.
const SET_UP_SEED: u64 = 1;

/// The protocols, each under the name its benchmarks carry.
const PROTOCOLS: [(&str, Protocol); 4] = [
  ("loso", Protocol::Loso),
  ("loso-stimulus", Protocol::LosoStimulus { percent: SHARE }),
  ("transfer-task", Protocol::TransferTask),
  ("enrollment", Protocol::Enrollment { percent: SHARE }),
];

/// The split of the dataset's sentences under `protocol`, with seed 0.
fn of(protocol: Protocol) -> Split {
  Split::new(protocol, EventKind::Sentence)
}

// The transfer protocol trains on one task at a time, so it has a fold for every subject and task.
/// The folds `protocol` makes of the dataset of `shape`: one for each subject it holds out.
fn folds(protocol: Protocol, shape: Shape) -> usize {
  match protocol {
    Protocol::TransferTask => shape.subjects * TASKS.len(),
    _ => shape.subjects,
  }
}

/// Whether `splits` came back as `outcome` with every one of its `folds` built, over every sentence of `shape`.
fn is_whole(splits: &Splits, outcome: Outcome, folds: usize, shape: Shape) -> bool {
  splits.outcome() == outcome
    && splits.folds().len() == folds
    && splits.skipped().is_empty()
    && splits.unit_rows().len() == shape.sentences_read()
}

/// The split benchmarks: `splits/*`.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape, readers: &mut Option<Readers>) -> Result<(), BenchError> {
  let sentences = shape.sentences_read() as u64;

  suite.bench("splits/units+loso/build", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    b.throughput_items(sentences);

    b.try_iter_with_setup(
      || readers.fresh(),
      |view| {
        let splits = view.splits(&of(Protocol::Loso))?;

        check(
          is_whole(&splits, Outcome::Created, shape.subjects, shape),
          "the table of sentences and the split are both built",
        )?;

        // Returned, so the tables are unmapped after the clock has stopped.
        Ok((splits, view))
      },
    )
  })?;

  for (name, protocol) in PROTOCOLS {
    let split = of(protocol);
    let folds = folds(protocol, shape);

    suite.bench(&format!("splits/{name}/build"), |b| {
      let scratch = b.scratch();
      let readers = lazily(readers, || Readers::write(scratch, shape))?;

      b.throughput_items(sentences);

      b.try_iter_with_setup(
        || {
          let view = readers.fresh()?;
          view.splits(&split.seed(SET_UP_SEED))?;

          Ok(view)
        },
        |view| {
          let splits = view.splits(&split)?;

          check(
            is_whole(&splits, Outcome::Created, folds, shape),
            "the split is built, with a fold for every subject it holds out",
          )?;

          Ok((splits, view))
        },
      )
    })?;

    suite.bench(&format!("splits/{name}/hit"), |b| {
      let scratch = b.scratch();
      let readers = lazily(readers, || Readers::write(scratch, shape))?;

      let view = readers.opened()?;
      let first = view.splits(&split)?;

      b.throughput_items(sentences);

      b.try_iter(|| {
        let again = view.splits(&split)?;

        check(
          is_whole(&again, Outcome::Hit, folds, shape) && again.key() == first.key(),
          "the split is found, not built again",
        )?;

        Ok(again)
      })
    })?;
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_protocol_has_a_name_of_its_own_and_only_transfer_has_a_fold_per_task() {
    let names: std::collections::HashSet<&str> = PROTOCOLS.iter().map(|(name, _)| *name).collect();

    assert_eq!(names.len(), PROTOCOLS.len());

    for (name, protocol) in PROTOCOLS {
      let expected = if name == "transfer-task" { 2 * 4 } else { 4 };

      assert_eq!(folds(protocol, Shape::QUICK), expected, "{name}");
    }
  }

  #[test]
  fn the_set_up_split_differs_from_the_benchmarks_own_only_in_its_seed() {
    let (own, set_up) = (of(Protocol::Loso), of(Protocol::Loso).seed(SET_UP_SEED));

    assert_ne!(own, set_up);
    assert_eq!((own.protocol, own.unit), (set_up.protocol, set_up.unit));
  }
}
