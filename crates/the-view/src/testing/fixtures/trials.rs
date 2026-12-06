//! The `trials` fixtures: cued trials with class labels over one continuous EEG stream, without gaze, and one long
//! continuous stream of them.

use the_ir::{ChannelKind, DatasetId, Event, EventKind, IrError, Level, Paradigm, SignalForm, StreamKind, Unit};
use the_store::{Key, Store};

use crate::testing::LABELS;
use crate::testing::build::{Cap, card, id, publish, samples};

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
  trials_of(
    store,
    id,
    &[("P01", "cued"), ("P02", "cued"), ("P03", "overt")],
    Cap::Bare,
  )
}

/// [`trials`] with five subjects, P01 to P05, all in task `cued`.
///
/// Five subjects are enough for a split, so this is what splits by class label are tested on.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn trial_cohort(store: &Store, id: &str) -> Result<Key, IrError> {
  trial_cohort_on(store, id, Cap::Bare)
}

/// [`trial_cohort`] with every EEG channel placed (a template on a golden-angle spiral over a 9 cm half sphere): the
/// same recordings, sample for sample, with channel positions.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn cap_trial_cohort(store: &Store, id: &str) -> Result<Key, IrError> {
  trial_cohort_on(store, id, Cap::Spiral)
}

/// [`trial_cohort`] on the montage `cap` says.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
fn trial_cohort_on(store: &Store, id: &str, cap: Cap) -> Result<Key, IrError> {
  let subjects = ["P01", "P02", "P03", "P04", "P05"];

  trials_of(store, id, &subjects.map(|subject| (subject, "cued")), cap)
}

/// [`trials`] with one recording per (subject, task) of `recordings`, on the montage `cap` says.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
fn trials_of(store: &Store, id: &str, recordings: &[(&str, &str)], cap: Cap) -> Result<Key, IrError> {
  const CHANNELS: usize = 64;
  const TRIALS: usize = 12;

  // The fixtures take their id as text; it is checked once here, so a bad one fails the fixture, not a panic.
  let id = &DatasetId::try_from(id)?;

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
        cap.montage("E", CHANNELS, ChannelKind::Eeg, Unit::Microvolt),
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

/// The rows of the one span of [`long_trials`]: longer than a block of band power, so it is transformed in blocks.
pub const LONG_ROWS: usize = 100_000;

/// The first row of [`long_trials`]' gap: ten NaN rows, so its span holds one run longer than a block and one shorter.
pub const LONG_GAP: usize = 90_000;

/// Builds and pins dataset `id`: one subject's cued trials over one continuous span of [`LONG_ROWS`] rows at 1 kHz.
///
/// Four EEG channels each carry a 10 Hz sine of amplitude `channel + 1` on a slow drift (0.05 Hz, amplitude 50), with
/// ten NaN rows from [`LONG_GAP`]. Trials of 500 rows start 700 rows into every 1,000 but the last, labelled from
/// [`LABELS`]: one crosses the gap, and one the middle of the run before it, where band power cuts it in two blocks.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn long_trials(store: &Store, id: &str) -> Result<Key, IrError> {
  const CHANNELS: usize = 4;
  const RATE_HZ: f64 = 1000.0;

  // The fixtures take their id as text; it is checked once here, so a bad one fails the fixture, not a panic.
  let id = &DatasetId::try_from(id)?;

  publish(
    store,
    card(id, Paradigm::ImaginedSpeech),
    vec![self::id(id, "P01", "cued")],
    SignalForm::Continuous,
    &[],
    |_, writer| {
      let eeg = writer.add_stream(
        "eeg",
        StreamKind::Neural,
        RATE_HZ,
        "synthetic",
        Cap::Bare.montage("E", CHANNELS, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let tau = 2.0 * std::f64::consts::PI;

      // Exact rows: a row count far below 2^53 is exact in f64.
      #[expect(clippy::cast_precision_loss, reason = "rows and channels far below 2^53")]
      #[expect(clippy::cast_possible_truncation, reason = "values of a few dozen fit an f32")]
      let samples: Vec<f32> = (0..LONG_ROWS)
        .flat_map(|row| {
          let t = row as f64 / RATE_HZ;
          let gap = (LONG_GAP..LONG_GAP + 10).contains(&row);

          (0..CHANNELS).map(move |channel| {
            if gap {
              return f32::NAN;
            }

            let value = (channel + 1) as f64 * (tau * 10.0 * t).sin() + 50.0 * (tau * 0.05 * t).sin();

            value as f32
          })
        })
        .collect();

      let span = writer.append_span(eeg, &samples, Some(0))?;

      for trial in 0..LONG_ROWS / 1000 - 1 {
        let label = writer.text(Level::Label, LABELS[trial % LABELS.len()])?;

        let event = writer.add_event(Event {
          text: Some(label),
          ..Event::new(EventKind::Trial)
        })?;

        writer.add_extent(event, eeg, span, (trial * 1000 + 700) as u64, 500)?;
      }

      Ok(())
    },
  )
}

/// The frequencies of [`tones`]' two sine channels, in Hz: one inside an EEG low-pass, one above it.
pub const TONES_HZ: [f64; 2] = [10.0, 60.0];

/// The offset every sample of [`tones`] sits on: what demeaning an epoch removes.
pub const TONES_OFFSET: f32 = 7.0;

/// Builds and pins dataset `id`: two subjects' cued trials over continuous signals at 1 kHz, the conditioning a view
/// applies made measurable.
///
/// Three EEG channels carry a sine at each of [`TONES_HZ`] (amplitude 1) and their sum, and one EOG channel a 1 Hz
/// sine of amplitude 3; every sample sits on [`TONES_OFFSET`]. Twelve trials of 600 rows start every 1,000 rows,
/// labelled from [`LABELS`]; no gaze.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn tones(store: &Store, id: &str) -> Result<Key, IrError> {
  const EEG: usize = 3;
  const RATE_HZ: f64 = 1000.0;
  const TRIALS: usize = 12;

  // The fixtures take their id as text; it is checked once here, so a bad one fails the fixture, not a panic.
  let id = &DatasetId::try_from(id)?;

  publish(
    store,
    card(id, Paradigm::ImaginedSpeech),
    vec![self::id(id, "P01", "cued"), self::id(id, "P02", "cued")],
    SignalForm::Continuous,
    &[],
    |_, writer| {
      let mut montage = Cap::Bare.montage("E", EEG, ChannelKind::Eeg, Unit::Microvolt);
      montage
        .channels
        .extend(Cap::Bare.montage("O", 1, ChannelKind::Eog, Unit::Microvolt).channels);

      let eeg = writer.add_stream("eeg", StreamKind::Neural, RATE_HZ, "synthetic", montage)?;
      let tau = 2.0 * std::f64::consts::PI;
      let rows = TRIALS * 1000;

      // Exact rows: a row count far below 2^53 is exact in f64.
      #[expect(clippy::cast_precision_loss, reason = "rows far below 2^53")]
      #[expect(clippy::cast_possible_truncation, reason = "values of a few units fit an f32")]
      let samples: Vec<f32> = (0..rows)
        .flat_map(|row| {
          let t = row as f64 / RATE_HZ;
          let [low, high] = TONES_HZ.map(|hz| (tau * hz * t).sin());

          [low, high, low + high, 3.0 * (tau * t).sin()].map(|value| value as f32 + TONES_OFFSET)
        })
        .collect();

      let span = writer.append_span(eeg, &samples, Some(0))?;

      for trial in 0..TRIALS {
        let label = writer.text(Level::Label, LABELS[trial % LABELS.len()])?;

        let event = writer.add_event(Event {
          text: Some(label),
          ..Event::new(EventKind::Trial)
        })?;

        writer.add_extent(event, eeg, span, (trial * 1000 + 200) as u64, 600)?;
      }

      Ok(())
    },
  )
}
