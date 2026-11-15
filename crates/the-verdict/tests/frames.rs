//! Readings from a view's frame, on a KaraOne-shaped trial cohort (class labels, no words) and a ZuCo-shaped reading
//! cohort (sentences with word counts), and their artifacts in the store.

use std::error::Error;

use the_ir::{ContentId, EventKind, StreamKind};
use the_store::{Cancel, Outcome, Store};
use the_verdict::{
  Fit, FloorCache, FloorInputs, FloorSpec, Gallery, GallerySpec, StoredReadings, VerdictError, column_readings,
  floor_ranking, frame_readings,
};
use the_view::testing::CohortSize;
use the_view::{Epoch, Frame, Masks, Protocol, Role, Signal, Split, Splits, View, testing};

/// What each test returns: its first error fails it.
type TestResult = Result<(), Box<dyn Error>>;

/// A view and everything a folded frame is made from.
struct Fold {
  /// The scratch directory holding the store.
  _root: tempfile::TempDir,
  /// The store.
  store: Store,
  /// The view.
  view: View,
  /// The masks.
  masks: Masks,
  /// The splits.
  splits: Splits,
  /// The frame of fold 0.
  frame: Frame,
}

/// A function that builds a synthetic dataset into a store under an id.
type Build = fn(&Store, &str) -> Result<the_store::Key, Box<dyn Error>>;

/// Builds the dataset `name` with `build`, then its sentence or trial epochs, masks, a LOSO split and fold 0.
fn fold(name: &str, anchor: EventKind, build: Build) -> Result<Fold, Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  build(&store, name)?;

  let view = View::open(&store, name)?;
  let stream = view.stream(StreamKind::Neural)?.to_owned();
  let epochs = view.epochs(&Epoch::new(anchor, stream))?;
  let masks = view.masks(&epochs, anchor)?;
  let splits = view.splits(&Split::new(Protocol::Loso, anchor))?;
  let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;

  Ok(Fold {
    _root: root,
    store,
    view,
    masks,
    splits,
    frame,
  })
}

/// The KaraOne-shaped cohort of five subjects in one task.
fn trials() -> Result<Fold, Box<dyn Error>> {
  fold("trials", EventKind::Trial, |store, name| {
    Ok(testing::trial_cohort(store, name)?)
  })
}

/// The shape of the reading cohort: five subjects each read six sentences of four words in two tasks.
const SIZE: CohortSize = CohortSize {
  subjects: 5,
  sentences: 6,
  words: 4,
  channels: 2,
};

/// The ZuCo-shaped cohort: sentences with words, every sentence of four words.
fn cohort() -> Result<Fold, Box<dyn Error>> {
  fold("cohort", EventKind::Sentence, |store, name| {
    Ok(testing::cohort(store, name, SIZE)?)
  })
}

/// The six readers: a sentence per stimulus without word events, and an aggregate recording.
fn readers() -> Result<Fold, Box<dyn Error>> {
  fold("readers", EventKind::Sentence, |store, name| {
    Ok(testing::readers(store, name)?)
  })
}

#[test]
fn trial_readings_carry_class_labels_as_stimuli_and_no_lengths() -> TestResult {
  let fold = trials()?;
  let found = the_verdict::Readings::from_frame(&fold.view, &fold.frame, &Cancel::new())?;
  let readings = &found.readings;

  assert_eq!(readings.subjects().len(), 5);
  assert_eq!(readings.tasks(), ["cued"]);
  assert_eq!(found.rows.len(), readings.len());
  assert!(found.rows.windows(2).all(|pair| pair[0] < pair[1]), "epoch rows rise");

  let stimuli: std::collections::BTreeSet<u64> = (0..readings.len()).map(|row| readings.stimulus(row)).collect();

  assert!(!stimuli.contains(&0), "every trial has a label");
  assert_eq!(stimuli.len(), 4, "alpha, beta, gamma and delta");
  assert!(
    (0..readings.len()).all(|row| readings.length(row).is_none()),
    "a trial has no words"
  );

  Ok(())
}

#[test]
fn the_held_out_subjects_readings_are_the_queries_and_every_reading_is_a_candidate() -> TestResult {
  let fold = trials()?;
  let found = the_verdict::Readings::from_frame(&fold.view, &fold.frame, &Cancel::new())?;
  let selection = found.selection()?;
  let held_out = &fold.splits.folds()[0].held_out;

  assert!(selection.queries.len() > 1);
  assert!(
    selection
      .queries
      .iter()
      .all(|&row| found.readings.subject_name(row) == held_out)
  );
  assert_eq!(selection.gallery.len(), found.readings.len());

  // Both the cross-reader gallery and the brain-free length floor run on it: a trial has no length, so the floor
  // cannot tell candidates apart and sits at chance.
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    &found.readings,
    &selection.queries,
    &selection.gallery,
  )?;

  let floor = floor_ranking(
    &FloorSpec::Length { tol: 0 },
    &gallery,
    &FloorInputs::default(),
    &Fit::None,
    &Cancel::new(),
  )?;

  assert_eq!(floor.scored(), selection.queries.len());
  assert_eq!(floor.excluded_no_positive, 0);

  Ok(())
}

#[test]
fn reading_lengths_are_the_word_counts_of_each_readings_sentence() -> TestResult {
  let fold = cohort()?;
  let found = the_verdict::Readings::from_frame(&fold.view, &fold.frame, &Cancel::new())?;
  let readings = &found.readings;
  let texts = fold.view.dataset().texts();

  assert_eq!(readings.tasks(), ["listen", "read"]);
  assert_eq!(readings.subjects().len(), SIZE.subjects);
  assert_eq!(readings.len(), SIZE.subjects * 2 * SIZE.sentences);

  for row in 0..readings.len() {
    let (_, text) = texts.get(ContentId(readings.stimulus(row))).ok_or("a sentence text")?;

    assert_eq!(readings.length(row), u32::try_from(SIZE.words).ok());
    assert_eq!(text.split_whitespace().count(), SIZE.words, "{text}");
  }

  // The tasks share half their sentences, so a stimulus is read by every subject in both tasks or in one.
  let shared = readings.stimulus_lengths().len();

  assert_eq!(shared, SIZE.stimuli());

  Ok(())
}

#[test]
fn an_aggregate_recording_is_not_a_reader_and_a_missing_text_is_stimulus_0() -> TestResult {
  let fold = readers()?;
  let found = the_verdict::Readings::from_frame(&fold.view, &fold.frame, &Cancel::new())?;
  let readings = &found.readings;

  assert_eq!(readings.tasks(), ["listen", "read"]);
  assert!(!readings.subjects().iter().any(|name| name == "grand"));
  assert!(
    (0..readings.len()).any(|row| readings.stimulus(row) == 0),
    "S1 has a sentence without text"
  );
  assert!(
    (0..readings.len()).all(|row| readings.length(row).is_none()),
    "no word events in this fixture"
  );

  Ok(())
}

#[test]
fn a_frame_outside_a_fold_has_readings_but_no_queries() -> TestResult {
  let fold = readers()?;
  let plain = fold.frame.epochs().clone();
  let frame = fold.view.frame(&plain, &Signal::default())?;
  let found = the_verdict::Readings::from_frame(&fold.view, &frame, &Cancel::new())?;

  assert!(!found.readings.is_empty());
  assert!(found.roles.iter().all(Option::is_none));
  assert!(matches!(found.selection(), Err(VerdictError::NotApplicable(_))));

  Ok(())
}

#[test]
fn a_frame_of_another_view_is_refused() -> TestResult {
  let fold = readers()?;
  let other = trials()?;

  assert!(matches!(
    the_verdict::Readings::from_frame(&other.view, &fold.frame, &Cancel::new()),
    Err(VerdictError::Readings(_))
  ));

  Ok(())
}

/// The readings of `fold`'s frame as a stored artifact.
fn stored(fold: &Fold, cancel: &Cancel) -> Result<StoredReadings, VerdictError> {
  frame_readings(&fold.store, &fold.view, &fold.frame, cancel)
}

#[test]
fn stored_readings_are_made_once_and_found_again_unchanged() -> TestResult {
  let fold = readers()?;
  let first = stored(&fold, &Cancel::new())?;
  let again = stored(&fold, &Cancel::new())?;

  assert_eq!((first.outcome, again.outcome), (Outcome::Created, Outcome::Hit));
  assert_eq!(first.key, again.key);
  assert_eq!(first.readings, again.readings);
  assert_eq!(
    first.readings,
    the_verdict::Readings::from_frame(&fold.view, &fold.frame, &Cancel::new())?
  );

  Ok(())
}

#[test]
fn every_fold_of_a_frame_shares_one_readings_artifact_and_reads_its_own_roles() -> TestResult {
  let fold = cohort()?;
  let first = stored(&fold, &Cancel::new())?;

  let next = fold.frame.clone().fold(&fold.masks, &fold.splits, 1)?;
  let second = frame_readings(&fold.store, &fold.view, &next, &Cancel::new())?;

  assert_eq!((first.outcome, second.outcome), (Outcome::Created, Outcome::Hit));
  assert_eq!(first.key, second.key, "the columns do not depend on the fold");
  assert_eq!(first.readings.readings, second.readings.readings);
  assert_eq!(first.readings.rows, second.readings.rows);
  assert_ne!(
    first.readings.with_role(Role::Test),
    second.readings.with_role(Role::Test),
    "each fold holds out its own subject"
  );
  assert_eq!(
    second.readings,
    the_verdict::Readings::from_frame(&fold.view, &next, &Cancel::new())?,
    "the stored columns and the live roles are what a fresh read gives"
  );

  Ok(())
}

#[test]
fn a_cancelled_build_publishes_nothing_and_the_rerun_makes_it() -> TestResult {
  let fold = readers()?;
  let cancel = Cancel::new();
  cancel.cancel();

  assert!(matches!(stored(&fold, &cancel), Err(VerdictError::Cancelled)));
  assert_eq!(stored(&fold, &Cancel::new())?.outcome, Outcome::Created);

  Ok(())
}

#[test]
fn a_floor_is_ranked_once_per_gallery_and_found_by_every_later_run() -> TestResult {
  let fold = cohort()?;
  let stored = stored(&fold, &Cancel::new())?;
  let selection = stored.readings.selection()?;
  let readings = &stored.readings.readings;
  let spec = FloorSpec::Length { tol: 1 };

  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReaderLengthBand { tol: 1 },
    readings,
    &selection.queries,
    &selection.gallery,
  )?;

  let cache = FloorCache::new(&fold.store);
  let inputs = FloorInputs::default();

  let first = cache.ranking(&spec, &gallery, &inputs, &Fit::None, &Cancel::new())?;
  let again = cache.ranking(&spec, &gallery, &inputs, &Fit::None, &Cancel::new())?;

  assert_eq!((first.outcome, again.outcome), (Outcome::Created, Outcome::Hit));
  assert_eq!(first.ranking, again.ranking);
  assert_eq!(
    first.ranking,
    floor_ranking(&spec, &gallery, &inputs, &Fit::None, &Cancel::new())?,
    "what is stored is what the floor ranks"
  );

  // Another gallery of the same readings is another artifact.
  let wider = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &selection.queries,
    &selection.gallery,
  )?;

  assert_eq!(
    cache
      .ranking(&spec, &wider, &inputs, &Fit::None, &Cancel::new())?
      .outcome,
    Outcome::Created
  );

  Ok(())
}

#[test]
fn a_cancelled_floor_stores_nothing() -> TestResult {
  let fold = cohort()?;
  let stored = stored(&fold, &Cancel::new())?;
  let selection = stored.readings.selection()?;

  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    &stored.readings.readings,
    &selection.queries,
    &selection.gallery,
  )?;

  let cache = FloorCache::new(&fold.store);
  let spec = FloorSpec::Length { tol: 0 };
  let cancel = Cancel::new();
  cancel.cancel();

  assert!(matches!(
    cache.ranking(&spec, &gallery, &FloorInputs::default(), &Fit::None, &cancel),
    Err(VerdictError::Cancelled)
  ));

  let rerun = cache.ranking(&spec, &gallery, &FloorInputs::default(), &Fit::None, &Cancel::new())?;

  assert_eq!(rerun.outcome, Outcome::Created);

  Ok(())
}

#[test]
fn column_readings_are_keyed_on_their_content() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  let fold = trials()?;
  let found = the_verdict::Readings::from_frame(&fold.view, &fold.frame, &Cancel::new())?;

  let (key, first) = column_readings(&store, &found.readings)?;
  let (same, again) = column_readings(&store, &found.readings)?;

  assert_eq!((first, again, key), (Outcome::Created, Outcome::Hit, same));

  let mut other = found.readings.columns().clone();
  other.length[0] += 1;
  let (changed, _) = column_readings(&store, &the_verdict::Readings::new(other)?)?;

  assert_ne!(changed, key);

  Ok(())
}
