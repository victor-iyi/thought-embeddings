//! Tests of [`floors_over`]: the same cards, outcomes, readings and spreads as the command line's fold loop, at any
//! window and thread count, on the synthetic trial and reading fixtures; at most a window of folds in flight, and one
//! fold at a time inside a store producer.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use the_ir::{EventKind, StreamKind};
use the_view::{Epoch, Protocol, Signal, Split, testing};

use super::*;
use crate::floor::fixture::on_threads;

/// What each test returns: its first error fails it.
type TestResult = Result<(), Box<dyn Error>>;

/// A synthetic dataset built into a scratch store, with what its folds are made from.
struct Setup {
  /// The scratch directory holding the store.
  root: tempfile::TempDir,
  /// The store.
  store: Store,
  /// The view.
  view: View,
  /// The frame before any fold.
  base: Frame,
  /// The masks.
  masks: Masks,
  /// The splits.
  splits: Splits,
  /// The gallery of its folds.
  gallery: GallerySpec,
}

/// The two fixtures: trials with class labels and no gaze (a reader gallery), and readings of sentences (a text
/// gallery).
#[derive(Clone, Copy, Debug)]
enum Fixture {
  /// `testing::trial_cohort`: five subjects, trials at 1 kHz.
  Trials,
  /// `testing::reading_cohort`: sentences read with gaze.
  Readings,
}

impl Fixture {
  /// Builds the fixture into a fresh scratch store.
  fn setup(self) -> Result<Setup, Box<dyn Error>> {
    let root = testing::tempdir()?;
    let store = Store::open(root.path())?;

    let (anchor, gallery) = match self {
      Self::Trials => {
        testing::trial_cohort(&store, "trials")?;

        (EventKind::Trial, GallerySpec::CrossReader)
      }
      Self::Readings => {
        testing::reading_cohort(&store, "reading")?;

        (EventKind::Sentence, GallerySpec::Text)
      }
    };
    let id = match self {
      Self::Trials => "trials",
      Self::Readings => "reading",
    };

    let view = View::open(&store, id)?;
    let stream = view.stream(StreamKind::Neural)?.to_owned();
    let epochs = view.epochs(&Epoch::new(anchor, stream))?;
    let masks = view.masks(&epochs, anchor)?;
    let splits = view.splits(&Split::new(Protocol::Loso, anchor))?;
    let base = view.frame(&epochs, &Signal::default())?;

    Ok(Setup {
      root,
      store,
      view,
      base,
      masks,
      splits,
      gallery,
    })
  }
}

impl Setup {
  /// Every fold of the splits.
  fn folds(&self) -> Vec<usize> {
    (0..self.splits.folds().len()).collect()
  }

  /// The request for `floors` scored with `context`.
  fn request<'a>(&'a self, floors: &'a [FloorSpec], context: &'a ScoringContext, lookahead: bool) -> FloorsOver<'a> {
    FloorsOver {
      view: &self.view,
      base: &self.base,
      masks: &self.masks,
      splits: &self.splits,
      gallery: self.gallery,
      floors,
      context,
      lookahead,
    }
  }

  /// The names of every object folder in the store.
  fn objects(&self) -> Result<BTreeSet<String>, std::io::Error> {
    objects(self.root.path())
  }
}

/// The names of every object folder under `root`.
fn objects(root: &Path) -> Result<BTreeSet<String>, std::io::Error> {
  let mut found = BTreeSet::new();

  for shard in std::fs::read_dir(root.join("objects"))? {
    for object in std::fs::read_dir(shard?.path())? {
      found.insert(object?.file_name().to_string_lossy().into_owned());
    }
  }

  Ok(found)
}

/// The command line's fold loop, as it ranks and scores each fold, written out here as the reference.
fn serial_loop(setup: &Setup, floors: &[FloorSpec], context: &ScoringContext) -> Result<FloorSweep, VerdictError> {
  let store = &setup.store;
  let cancel = Cancel::new();
  let inputs = FloorInputs::default();
  let mut folds = Vec::new();
  let mut by_floor: Vec<Vec<Scorecard>> = vec![Vec::new(); floors.len()];

  for fold in setup.folds() {
    let frame = setup.base.clone().fold(&setup.masks, &setup.splits, fold)?;
    let stored = frame_readings(store, &setup.view, &frame, &cancel)?;
    let readings = &stored.readings.readings;
    let selection = stored.readings.selection()?;

    let texts = setup.gallery.is_text().then(|| stimuli(readings));
    let gallery = build(setup.gallery, readings, &selection.queries, texts.as_deref())?;

    let cached = FloorCache::new(store).rankings(floors, &gallery, &inputs, &Fit::None, &cancel)?;
    let cards = floor_scorecards(&gallery, readings, &cached.rankings, context, &cancel)?;
    let held_out = setup.splits.folds()[fold].held_out.clone();

    for (slot, (_, card)) in by_floor.iter_mut().zip(&cards) {
      slot.push(card.clone());
    }

    folds.push(FoldFloors {
      fold,
      held_out,
      readings: stored.key,
      cards,
      outcomes: cached.outcomes,
      hits: cached.hits,
      made: cached.made,
    });
  }

  let spreads = if folds.len() > 1 {
    floors
      .iter()
      .zip(&by_floor)
      .map(|(floor, cards)| Ok((floor.clone(), LosoSummary::from_folds(cards)?)))
      .collect::<Result<_, VerdictError>>()?
  } else {
    Vec::new()
  };

  Ok(FloorSweep { folds, spreads })
}

/// A sweep as text: every field, every f64 printed exactly.
fn printed(sweep: &FloorSweep) -> String {
  format!("{:?}", (&sweep.folds, &sweep.spreads))
}

/// The floors and context the tests score with.
fn floors_and_context(gallery: GallerySpec) -> (Vec<FloorSpec>, ScoringContext) {
  let floors = FloorSpec::defaults_for(gallery, &FloorInputs::default());
  let context = ScoringContext {
    dataset: "synthetic".into(),
    ..ScoringContext::default()
  };

  (floors, context)
}

#[test]
fn floors_over_equals_the_serial_fold_loop() -> TestResult {
  for fixture in [Fixture::Trials, Fixture::Readings] {
    let reference = fixture.setup()?;
    let (floors, context) = floors_and_context(reference.gallery);
    let want = serial_loop(&reference, &floors, &context)?;

    assert!(want.folds.len() > 1, "{fixture:?}");

    for threads in [1, 4] {
      for lookahead in [false, true] {
        let setup = fixture.setup()?;
        let request = setup.request(&floors, &context, lookahead);
        let mut seen = Vec::new();

        let found = on_threads(threads, || {
          floors_over(&setup.store, &request, &setup.folds(), &Cancel::new(), &mut |fold| {
            seen.push(fold.fold);
          })
        })?;

        let case = format!("{fixture:?}, {threads} threads, lookahead {lookahead}");

        assert_eq!(seen, setup.folds(), "{case}");
        assert_eq!(printed(&found), printed(&want), "{case}");

        for (one, other) in found.folds.iter().zip(&want.folds) {
          assert_eq!(
            (&one.readings, &one.outcomes),
            (&other.readings, &other.outcomes),
            "{case}"
          );
        }
      }
    }
  }

  Ok(())
}

/// [`floors_over_in`] with `in_flight` folds side by side, and each fold's place in the count of folds started when
/// it was reported.
fn counted(setup: &Setup, request: &FloorsOver<'_>, in_flight: usize) -> Result<Vec<(usize, usize)>, VerdictError> {
  let window = Window {
    in_flight,
    started: AtomicUsize::new(0),
  };
  let mut counts = Vec::new();

  floors_over_in(
    &setup.store,
    request,
    &setup.folds(),
    &Cancel::new(),
    &mut |fold| counts.push((fold.fold, window.started.load(Ordering::SeqCst))),
    &window,
  )?;

  Ok(counts)
}

#[test]
fn floors_over_runs_its_folds_in_windows_of_the_bound() -> TestResult {
  let setup = Fixture::Trials.setup()?;
  let (floors, context) = floors_and_context(setup.gallery);
  let request = setup.request(&floors, &context, true);
  let folds = setup.folds();

  assert!(folds.len() > 2, "the fixture fills more than one window");

  for in_flight in [1, FOLDS_IN_FLIGHT, 3] {
    let counts = counted(&setup, &request, in_flight)?;

    // At fold k's report, its whole window has started and no fold past it: never more than the bound in flight.
    let want: Vec<(usize, usize)> = folds
      .iter()
      .map(|&fold| (fold, ((fold / in_flight + 1) * in_flight).min(folds.len())))
      .collect();

    assert_eq!(counts, want, "{in_flight} in flight");
  }

  Ok(())
}

#[test]
fn every_window_and_thread_count_gives_the_bytes_of_one_fold_after_another() -> TestResult {
  for fixture in [Fixture::Trials, Fixture::Readings] {
    let reference = fixture.setup()?;
    let (floors, context) = floors_and_context(reference.gallery);
    let want = printed(&serial_loop(&reference, &floors, &context)?);

    for threads in [1, 8] {
      for in_flight in [1, 3, usize::MAX] {
        let setup = fixture.setup()?;
        let request = setup.request(&floors, &context, true);
        let window = Window {
          in_flight,
          started: AtomicUsize::new(0),
        };

        let found = on_threads(threads, || {
          floors_over_in(
            &setup.store,
            &request,
            &setup.folds(),
            &Cancel::new(),
            &mut |_| {},
            &window,
          )
        })?;

        assert_eq!(
          printed(&found),
          want,
          "{fixture:?}, {threads} threads, {in_flight} in flight"
        );
      }
    }
  }

  Ok(())
}

#[test]
fn the_lookahead_makes_exactly_the_artifacts_the_serial_loop_makes() -> TestResult {
  let serial = Fixture::Trials.setup()?;
  let ahead = Fixture::Trials.setup()?;
  let (floors, context) = floors_and_context(serial.gallery);

  assert_eq!(serial.objects()?, ahead.objects()?, "the fixtures start alike");

  serial_loop(&serial, &floors, &context)?;
  floors_over(
    &ahead.store,
    &ahead.request(&floors, &context, true),
    &ahead.folds(),
    &Cancel::new(),
    &mut |_| {},
  )?;

  assert_eq!(serial.objects()?, ahead.objects()?);

  Ok(())
}

#[test]
fn a_failing_fold_is_reported_after_the_folds_before_it() -> TestResult {
  let setup = Fixture::Trials.setup()?;
  let (floors, context) = floors_and_context(setup.gallery);
  let past = setup.splits.folds().len();

  for lookahead in [false, true] {
    let mut seen = Vec::new();

    let failed = floors_over(
      &setup.store,
      &setup.request(&floors, &context, lookahead),
      &[0, 1, past],
      &Cancel::new(),
      &mut |fold| seen.push(fold.fold),
    );

    assert!(
      matches!(failed, Err(VerdictError::View(_))),
      "lookahead {lookahead}: {failed:?}"
    );
    assert_eq!(seen, [0, 1], "lookahead {lookahead}");
  }

  Ok(())
}

#[test]
fn inside_apart_floors_over_takes_one_fold_at_a_time() -> TestResult {
  let setup = Fixture::Trials.setup()?;
  let (floors, context) = floors_and_context(setup.gallery);
  let request = setup.request(&floors, &context, true);

  let counts = the_store::apart(|| counted(&setup, &request, FOLDS_IN_FLIGHT))??;
  let want: Vec<(usize, usize)> = setup.folds().iter().map(|&fold| (fold, fold + 1)).collect();

  assert_eq!(counts, want);

  Ok(())
}
