//! The `blocks` fixture: trials nested in block trials that have samples of their own, with NaN samples and
//! one trial outside its block.

use the_ir::{
  ChannelKind, DatasetId, Event, EventId, EventKind, FeatureSpec, IrError, Level, Paradigm, SignalForm, StreamKind,
  Unit,
};
use the_store::{Key, Store};

use crate::testing::LABELS;
use crate::testing::build::{card, id, montage, publish, samples};

/// Builds and pins dataset `id`: trials nested in block trials that have samples of their own.
///
/// One subject has one continuous 4-channel EEG span at 250 Hz. Two block trials of 400 rows (rows 0 and 400 on) each
/// hold three trials of 100 rows (from 100 x trial into its block). The last trial has two extents of 50 rows, the
/// later one written first. Feature `rt` is 10 x block on a block and 10 x block + trial on a trial.
///
/// Samples are NaN on rows 150..160 and 600..700 (every channel) and at row 520, channel 2. Last (event 8), a fourth
/// trial of block 1 (rt 14) has its extent at rows 450..470, in block 2's rows: outside its own block.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn blocks(store: &Store, id: &str) -> Result<Key, IrError> {
  const CHANNELS: usize = 4;

  // The fixtures take their id as text; it is checked once here, so a bad one fails the fixture, not a panic.
  let id = &DatasetId::try_from(id)?;

  let feature = FeatureSpec {
    name: "rt".into(),
    event: EventKind::Trial,
    unit: "ms".into(),
    description: "response time".into(),
  };

  let ids = vec![self::id(id, "B01", "cued")];

  publish(
    store,
    card(id, Paradigm::ImaginedSpeech),
    ids,
    SignalForm::Continuous,
    &[feature],
    |ordinal, writer| {
      let eeg = writer.add_stream(
        "eeg",
        StreamKind::Neural,
        250.0,
        "synthetic",
        montage("E", CHANNELS, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let mut values = samples(ordinal, 0, 800, CHANNELS);

      // NaN as a source records it: rows 150..160 on every channel, one element (row 520, channel 2), and rows
      // 600..700 (trial 6) entirely.
      for row in (150..160).chain(600..700) {
        values[row * CHANNELS..(row + 1) * CHANNELS].fill(f32::NAN);
      }

      values[520 * CHANNELS + 2] = f32::NAN;

      let span = writer.append_span(eeg, &values, Some(0))?;

      for block in 1..=2_u8 {
        let parent = writer.add_event(Event::new(EventKind::Trial))?;
        writer.set_feature(parent, 0, f32::from(10 * block))?;
        writer.add_extent(parent, eeg, span, u64::from(block - 1) * 400, 400)?;

        for trial in 1..=3_u8 {
          let label = writer.text(Level::Label, LABELS[usize::from(trial)])?;

          let event = writer.add_event(Event {
            parent: Some(parent),
            text: Some(label),
            ordinal: u32::from(trial - 1),
            ..Event::new(EventKind::Trial)
          })?;

          writer.set_feature(event, 0, f32::from(10 * block + trial))?;

          let onset = u64::from(block - 1) * 400 + u64::from(trial) * 100;

          if (block, trial) == (2, 3) {
            writer.add_extent(event, eeg, span, onset + 50, 50)?;
            writer.add_extent(event, eeg, span, onset, 50)?;
          } else {
            writer.add_extent(event, eeg, span, onset, 100)?;
          }
        }
      }

      // Written last (event 8): a trial of block 1 whose samples lie in block 2's rows, outside its own block.
      let label = writer.text(Level::Label, LABELS[0])?;

      let stray = writer.add_event(Event {
        parent: Some(EventId(0)),
        text: Some(label),
        ordinal: 3,
        ..Event::new(EventKind::Trial)
      })?;

      writer.set_feature(stray, 0, 14.0)?;
      writer.add_extent(stray, eeg, span, 450, 20)?;

      Ok(())
    },
  )
}
