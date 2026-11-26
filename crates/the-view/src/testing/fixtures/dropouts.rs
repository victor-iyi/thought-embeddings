//! The `dropouts` fixture: trials over EEG with NaN where a source dropped samples, in the second and third
//! recordings but not the first.

use the_ir::{ChannelKind, DatasetId, Event, EventKind, IrError, Level, Paradigm, SignalForm, StreamKind, Unit};
use the_store::{Key, Store};

use crate::testing::LABELS;
use crate::testing::build::{card, id, montage, publish, samples};

/// Builds and pins dataset `id`: trials over EEG with NaN where a source dropped samples.
///
/// Subjects D01 and D02 are in task `rest` and D03 in task `move`, with one recording each: one continuous 2-channel
/// EEG span of 60 rows at 100 Hz. Three trials of 20 rows (rows 0, 20 and 40 on) are labelled from [`LABELS`].
///
/// Samples are NaN nowhere in D01; at row 25 on both channels in D02; and at row 5 on channel 1 and rows 40..60 on
/// both channels in D03. So the NaN lies in recordings other than the first, and one task has none.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn dropouts(store: &Store, id: &str) -> Result<Key, IrError> {
  const CHANNELS: usize = 2;
  const TRIALS: usize = 3;
  const ROWS: usize = 20;

  // The fixtures take their id as text; it is checked once here, so a bad one fails the fixture, not a panic.
  let id = &DatasetId::try_from(id)?;

  let ids = [("D01", "rest"), ("D02", "rest"), ("D03", "move")]
    .iter()
    .map(|(subject, task)| self::id(id, subject, task))
    .collect();

  publish(
    store,
    card(id, Paradigm::ImaginedSpeech),
    ids,
    SignalForm::Continuous,
    &[],
    |ordinal, writer| {
      let eeg = writer.add_stream(
        "eeg",
        StreamKind::Neural,
        100.0,
        "synthetic",
        montage("E", CHANNELS, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let mut values = samples(ordinal, 0, TRIALS * ROWS, CHANNELS);

      match ordinal {
        1 => values[25 * CHANNELS..26 * CHANNELS].fill(f32::NAN),
        2 => {
          values[5 * CHANNELS + 1] = f32::NAN;
          values[40 * CHANNELS..60 * CHANNELS].fill(f32::NAN);
        }
        _ => {}
      }

      let span = writer.append_span(eeg, &values, Some(0))?;

      for (trial, label) in LABELS.iter().enumerate().take(TRIALS) {
        let label = writer.text(Level::Label, label)?;

        let event = writer.add_event(Event {
          text: Some(label),
          ..Event::new(EventKind::Trial)
        })?;

        writer.add_extent(event, eeg, span, (trial * ROWS) as u64, ROWS as u64)?;
      }

      Ok(())
    },
  )
}
