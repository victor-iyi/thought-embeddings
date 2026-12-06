//! Tests of the `verdict.gaze` artifact: the stored table is [`gaze_features`]'s, bit for bit, made once per fold,
//! word readings have a table of their own, one epoch a row, and nothing is stored for a frame without gaze or a
//! cancelled build.

use std::collections::BTreeSet;
use std::error::Error;

use the_ir::EventKind;
use the_view::{Epoch, Protocol, Signal, Split, Splits, testing};

use super::*;
use crate::unit_readings;

/// What each test returns: its first error fails it.
type TestResult = Result<(), Box<dyn Error>>;

/// The reading fixture in a scratch store, with its splits over sentences.
struct Reading {
  /// The scratch directory holding the store.
  root: tempfile::TempDir,
  /// The store.
  store: Store,
  /// The view.
  view: View,
  /// The splits.
  splits: Splits,
}

impl Reading {
  /// Builds the fixture.
  fn new() -> Result<Self, Box<dyn Error>> {
    let root = testing::tempdir()?;
    let store = Store::open(root.path())?;
    testing::reading_cohort(&store, "reading")?;

    let view = View::open(&store, "reading")?;
    let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

    Ok(Self {
      root,
      store,
      view,
      splits,
    })
  }

  /// Fold `fold` of the frame of `anchor` epochs, masked over sentences.
  fn fold(&self, anchor: EventKind, fold: usize) -> Result<Frame, Box<dyn Error>> {
    let epochs = self.view.epochs(&Epoch::new(anchor, "eeg"))?;
    let masks = self.view.masks(&epochs, EventKind::Sentence)?;

    Ok(
      self
        .view
        .frame(&epochs, &Signal::default())?
        .fold(&masks, &self.splits, fold)?,
    )
  }

  /// The names of every object folder in the store.
  fn objects(&self) -> Result<BTreeSet<String>, std::io::Error> {
    let mut found = BTreeSet::new();

    for shard in std::fs::read_dir(self.root.path().join("objects"))? {
      for object in std::fs::read_dir(shard?.path())? {
        found.insert(object?.file_name().to_string_lossy().into_owned());
      }
    }

    Ok(found)
  }
}

/// Every value's bits.
fn bits(features: &GazeFeatures) -> Vec<u64> {
  features.values.as_slice().iter().map(|value| value.to_bits()).collect()
}

#[test]
fn stored_gaze_equals_gaze_features_bit_for_bit() -> TestResult {
  let reading = Reading::new()?;
  let frame = reading.fold(EventKind::Fixation, 0)?;
  let units = unit_readings(&reading.store, &reading.view, &frame, &Cancel::new())?;
  let want = gaze_features(&reading.view, &frame, &units.readings, &Cancel::new())?.ok_or("fixations carry gaze")?;

  let made = stored_gaze(&reading.store, &reading.view, &frame, &units, &Cancel::new())?.ok_or("made")?;
  let read = stored_gaze(&reading.store, &reading.view, &frame, &units, &Cancel::new())?.ok_or("read")?;

  assert_eq!((made.outcome, read.outcome), (Outcome::Created, Outcome::Hit));
  assert!(!want.values.is_empty());

  for found in [&made.features, &read.features] {
    assert_eq!(bits(found), bits(&want));
    assert_eq!((found.values.dim(), found.folded), (want.values.dim(), want.folded));
  }

  Ok(())
}

#[test]
fn word_gaze_is_each_epochs_own_row() -> TestResult {
  let reading = Reading::new()?;
  let frame = reading.fold(EventKind::Fixation, 0)?;
  let words = crate::artifacts::word_readings(&reading.store, &reading.view, &frame, true, &Cancel::new())?;

  let made = stored_word_gaze(&reading.store, &reading.view, &frame, &words, &Cancel::new())?.ok_or("made")?;
  let read = stored_word_gaze(&reading.store, &reading.view, &frame, &words, &Cancel::new())?.ok_or("read")?;
  let units = unit_readings(&reading.store, &reading.view, &frame, &Cancel::new())?;
  let sentences = stored_gaze(&reading.store, &reading.view, &frame, &units, &Cancel::new())?.ok_or("sentences")?;

  assert_eq!((made.outcome, read.outcome), (Outcome::Created, Outcome::Hit));
  assert_ne!(made.key, sentences.key, "word gaze is its own table");
  assert_eq!(
    made.features.values.len(),
    words.readings.units.len(),
    "one row per word reading"
  );

  // Each row counts one epoch, and its duration is that epoch's length in seconds.
  for (index, &epoch) in words.readings.units.iter().enumerate() {
    let row = made.features.values.row(index);
    let seconds = crate::stats::as_f64(frame.length(epoch).unwrap_or(0)) / frame.rate_hz();

    assert_eq!(row[0], 1.0, "reading {index} is one epoch");
    assert!(
      (row[3] - seconds).abs() < 1e-12,
      "reading {index}: {} s, not {seconds} s",
      row[3]
    );
  }

  Ok(())
}

#[test]
fn gaze_is_made_once_per_fold() -> TestResult {
  let reading = Reading::new()?;
  let mut keys = Vec::new();

  for fold in [0, 1] {
    let frame = reading.fold(EventKind::Fixation, fold)?;
    let units = unit_readings(&reading.store, &reading.view, &frame, &Cancel::new())?;

    let first = stored_gaze(&reading.store, &reading.view, &frame, &units, &Cancel::new())?.ok_or("gaze")?;
    let again = stored_gaze(&reading.store, &reading.view, &frame, &units, &Cancel::new())?.ok_or("gaze")?;

    assert_eq!(
      (first.outcome, again.outcome),
      (Outcome::Created, Outcome::Hit),
      "fold {fold}"
    );
    assert_eq!(first.key, again.key);
    keys.push(first.key);
  }

  assert_ne!(keys[0], keys[1], "another fold, another key");

  Ok(())
}

#[test]
fn a_frame_without_a_gaze_route_stores_nothing() -> TestResult {
  let reading = Reading::new()?;
  let frame = reading.fold(EventKind::Sentence, 0)?;
  let units = unit_readings(&reading.store, &reading.view, &frame, &Cancel::new())?;
  let before = reading.objects()?;

  let found = stored_gaze(&reading.store, &reading.view, &frame, &units, &Cancel::new())?;

  assert!(found.is_none());
  assert_eq!(reading.objects()?, before);

  Ok(())
}

#[test]
fn a_cancelled_gaze_build_publishes_nothing() -> TestResult {
  let reading = Reading::new()?;
  let frame = reading.fold(EventKind::Fixation, 0)?;
  let units = unit_readings(&reading.store, &reading.view, &frame, &Cancel::new())?;
  let before = reading.objects()?;
  let cancel = Cancel::new();

  cancel.cancel();

  let stopped = stored_gaze(&reading.store, &reading.view, &frame, &units, &cancel);

  assert!(matches!(stopped, Err(VerdictError::Cancelled)), "{stopped:?}");
  assert_eq!(reading.objects()?, before);

  let rerun = stored_gaze(&reading.store, &reading.view, &frame, &units, &Cancel::new())?.ok_or("gaze")?;

  assert_eq!(rerun.outcome, Outcome::Created);

  Ok(())
}
