//! The `trials` fixtures: cued trials with class labels over one continuous EEG stream, without gaze.

use the_ir::{ChannelKind, Event, EventKind, IrError, Level, Paradigm, SignalForm, StreamKind, Unit};
use the_store::{Key, Store};

use crate::testing::LABELS;
use crate::testing::build::{card, id, montage, publish, samples};

/// Builds and pins dataset `id`: cued trials with class labels over continuous EEG, without gaze.
///
/// Three subjects have one recording each (task `cued` for two, `overt` for the third), with one continuous
/// 64-channel EEG span at 1 kHz. Trials of 500 to 800 rows start every 1,000 rows and are labelled from [`LABELS`].
/// The last trial has no samples.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn trials(store: &Store, id: &str) -> Result<Key, IrError> {
  trials_of(store, id, &[("P01", "cued"), ("P02", "cued"), ("P03", "overt")])
}

/// [`trials`] with five subjects, P01 to P05, all in task `cued`.
///
/// Five subjects are enough for a split, so this is what splits by class label are tested on.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn trial_cohort(store: &Store, id: &str) -> Result<Key, IrError> {
  let subjects = ["P01", "P02", "P03", "P04", "P05"];

  trials_of(store, id, &subjects.map(|subject| (subject, "cued")))
}

/// [`trials`] with one recording per (subject, task) of `recordings`.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
fn trials_of(store: &Store, id: &str, recordings: &[(&str, &str)]) -> Result<Key, IrError> {
  const CHANNELS: usize = 64;
  const TRIALS: usize = 12;

  let ids = recordings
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
        1000.0,
        "synthetic",
        montage("E", CHANNELS, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let rows = TRIALS * 1000;
      let span = writer.append_span(eeg, &samples(ordinal, 0, rows, CHANNELS), Some(0))?;

      for trial in 0..TRIALS {
        let label = writer.text(Level::Label, LABELS[trial % LABELS.len()])?;

        let event = writer.add_event(Event {
          text: Some(label),
          ..Event::new(EventKind::Trial)
        })?;

        if trial + 1 < TRIALS {
          writer.add_extent(
            event,
            eeg,
            span,
            (trial * 1000 + 100) as u64,
            (500 + (trial % 4) * 100) as u64,
          )?;
        }
      }

      Ok(())
    },
  )
}
