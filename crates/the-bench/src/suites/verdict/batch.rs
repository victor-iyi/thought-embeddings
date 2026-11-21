//! The rows that time a view's floors fold by fold through `floors_over`: every fold of the view suite's dataset into
//! an empty store, the next fold prepared while the current one ranks, and the same one fold at a time.

use the::ir::EventKind;
use the::store::Cancel;
use the::verdict::{FloorInputs, FloorSpec, FloorsOver, GallerySpec, ScoringContext, floors_over};
use the::view::{Epoch, Protocol, Signal, Split};

use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::view::dataset::{Readers, Shape};

/// The stream the view suite's dataset records.
const STREAM: &str = "eeg";

/// Every fold's floors of a fresh copy of the view suite's dataset, with or without the lookahead, and the printed
/// sweep: what the two rows compare.
fn sweep(readers: &Readers, lookahead: bool) -> Result<String, BenchError> {
  let view = readers.opened()?;
  let epochs = view.epochs(&Epoch::new(EventKind::Sentence, STREAM))?;
  let masks = view.masks(&epochs, EventKind::Sentence)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  let base = view.frame(&epochs, &Signal::default())?;
  let floors = FloorSpec::defaults_for(GallerySpec::CrossReader, &FloorInputs::default());
  let context = ScoringContext {
    dataset: "bench-readers (sentence readings)".into(),
    ..ScoringContext::default()
  };
  let request = FloorsOver {
    view: &view,
    base: &base,
    masks: &masks,
    splits: &splits,
    gallery: GallerySpec::CrossReader,
    floors: &floors,
    context: &context,
    lookahead,
  };
  let folds: Vec<usize> = (0..splits.folds().len()).collect();

  let found = floors_over(view.store(), &request, &folds, &Cancel::new(), &mut |_| {})?;

  check(found.folds.len() == folds.len(), "every fold of the dataset is ranked")?;
  check(
    found
      .folds
      .iter()
      .all(|fold| fold.hits == 0 && fold.made == floors.len()),
    "every floor is made, none found",
  )?;

  Ok(format!("{:?}", (&found.folds, &found.spreads)))
}

/// The benchmarks `floors/loso/lookahead` and `floors/loso/serial`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the dataset cannot be written or a fold cannot be ranked, and [`BenchError::Check`]
/// if a fold is missing, a floor was found rather than made, or the two rows' sweeps differ.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let shape = suite.sized(Shape::FULL, Shape::QUICK);

  // Checked once: the serial sweep's cards are the lookahead's, bit for bit.
  let mut serial: Option<String> = None;

  for (name, lookahead) in [("floors/loso/serial", false), ("floors/loso/lookahead", true)] {
    suite.bench(name, |b| {
      let scratch = b.scratch();

      b.throughput_items(shape.subjects as u64);

      // Each iteration starts from a dataset with no view: written in the set-up, which is not timed.
      b.try_iter_with_setup(
        || Readers::write(scratch, shape),
        |readers| {
          let printed = sweep(&readers, lookahead)?;

          match &serial {
            Some(want) => check(*want == printed, "the lookahead's cards equal the serial loop's")?,
            None => serial = Some(printed),
          }

          Ok(readers)
        },
      )
    })?;
  }

  Ok(())
}
