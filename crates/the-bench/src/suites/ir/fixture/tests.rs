//! Tests of the synthetic recording: what a written one holds.

use the::ir::Recording;
use the::ir::layout::{event, extent};

use super::*;
use crate::testing::TestResult;

/// A recording small enough to count by hand.
const SMALL: Shape = Shape {
  sentences: 3,
  words: 4,
  fixation_rows: 5,
  channels: 6,
};

#[test]
fn a_written_recording_opens_and_holds_what_its_shape_counts() -> TestResult {
  let dir = crate::testing::scratch()?;
  let (meta, _) = Fixture::new(SMALL).write(dir.path(), "S01")?;
  let recording = Recording::open(dir.path())?;

  assert_eq!(recording.meta(), &meta);
  assert_eq!(recording.events()?.len(), SMALL.events());
  assert_eq!(recording.extents()?.len(), SMALL.extents());

  let spans: usize = (0..recording.streams().len())
    .map(|stream| recording.spans(stream).map(<[_]>::len))
    .sum::<Result<usize, _>>()?;

  assert_eq!(spans, SMALL.spans());

  let sample_bytes: u64 = recording
    .streams()
    .iter()
    .map(|stream| stream.meta.rows * stream.meta.montage.channels.len() as u64 * 4)
    .sum();

  assert_eq!(sample_bytes, SMALL.sample_bytes());

  Ok(())
}

#[test]
fn the_epochs_of_the_neural_stream_cover_what_the_shape_says() -> TestResult {
  let dir = crate::testing::scratch()?;
  Fixture::new(SMALL).write(dir.path(), "S01")?;

  let recording = Recording::open(dir.path())?;
  let neural = recording.stream_index(NEURAL).ok_or("the neural stream")?;
  let (mut epochs, mut bytes) = (0, 0);

  for row in recording.extents()? {
    if usize::try_from(row[extent::STREAM])? == neural {
      epochs += 1;
      bytes += size_of_val(recording.extent_samples(row)?) as u64;
    }
  }

  assert_eq!(epochs, SMALL.epochs());
  assert_eq!(bytes, SMALL.epoch_bytes());

  Ok(())
}

#[test]
fn every_word_has_both_features_and_one_fixation_under_it() -> TestResult {
  let dir = crate::testing::scratch()?;
  Fixture::new(SMALL).write(dir.path(), "S01")?;

  let recording = Recording::open(dir.path())?;
  let events = recording.events()?;
  let features = recording.features()?.ok_or("the features table")?;

  for (index, row) in events.iter().enumerate() {
    let values = &features[index * 2..index * 2 + 2];

    if row[event::KIND] == EventKind::Word.code() {
      assert_eq!(values, [10.0, 1.0]);
      assert_eq!(events[index + 1][event::KIND], EventKind::Fixation.code());
      assert_eq!(usize::try_from(events[index + 1][event::PARENT])?, index);
    } else {
      assert!(values.iter().all(|value| value.is_nan()));
    }
  }

  Ok(())
}

#[test]
fn two_spans_of_a_stream_hold_different_samples() -> TestResult {
  let dir = crate::testing::scratch()?;
  Fixture::new(SMALL).write(dir.path(), "S01")?;

  let recording = Recording::open(dir.path())?;

  assert_ne!(recording.span_samples(0, 0)?, recording.span_samples(0, 1)?);

  Ok(())
}
