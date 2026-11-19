//! [`GazeFeatures`]: what gaze alone says about each unit reading (which words have EEG, how many epochs, how long
//! each fixation lasted), read from the frame's tables and never from a sample.

use rayon::prelude::*;
use the_store::Cancel;
use the_view::{Frame, UnitMembers, View};

use super::units::UnitReadings;
use super::{check_dataset, count_words};
use crate::stats::as_f64;
use crate::{Embeddings, VerdictError};

/// Word slots of [`GazeFeatures`]: a unit's words from this index on fold into the last slot.
pub const GAZE_SLOTS: usize = 64;

/// Values per unit of [`GazeFeatures`]: eight summaries, then a presence flag and a duration per word slot.
pub const GAZE_WIDTH: usize = 8 + 2 * GAZE_SLOTS;

/// The name THE-IR gives the fixation event kind: only epochs anchored on fixations carry gaze.
const FIXATION: &str = "fixation";

/// What gaze alone says about each unit reading, one row per reading of a [`UnitReadings`], in its unit order.
///
/// A row holds, in order: the count of members (epochs), the unit's word count as written, members over words (0
/// when the word count is 0); the sum, mean, population deviation, minimum and maximum of the members' durations in
/// seconds; then for each of [`GAZE_SLOTS`] word slots a presence flag (1 when an epoch lies on that word), and then
/// for each slot the summed duration of its epochs. A word at or past index [`GAZE_SLOTS`] folds into the last slot
/// (presence 1, durations added) and is counted in `folded`.
#[derive(Clone, Debug, PartialEq)]
pub struct GazeFeatures {
  /// The values: one row of [`GAZE_WIDTH`] per unit reading.
  pub values: Embeddings,
  /// How many epochs lay on a word at or past index [`GAZE_SLOTS`], folded into the last slot.
  pub folded: u64,
}

/// What gaze alone says about each unit reading of `units`: which words have an epoch, how many epochs, and how long
/// each lasted, read from the frame's tables (its unit members, word indexes, word counts, epoch lengths and rate).
/// No EEG sample is read.
///
/// `None` when the frame's epochs are not anchored on fixations: a trial, a sentence or a word epoch has no gaze
/// route, and a report says so.
///
/// # Errors
///
/// [`VerdictError::Readings`] when `frame` was made over another dataset than `view`'s or a unit of `units` holds
/// no epoch of the frame, [`VerdictError::View`] outside a fold, and [`VerdictError::Cancelled`] when `cancel`
/// fires.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_store::{Cancel, Store};
/// use the_verdict::{GAZE_WIDTH, Readings, gaze_features};
/// use the_view::{Epoch, Protocol, Signal, Split, View, testing};
///
/// let root = testing::tempdir()?;
/// let store = Store::open(root.path())?;
/// testing::reading_cohort(&store, "reading")?;
///
/// let view = View::open(&store, "reading")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
/// let masks = view.masks(&epochs, EventKind::Sentence)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
/// let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
///
/// let units = Readings::from_units(&view, &frame, &Cancel::new())?;
/// let gaze = gaze_features(&view, &frame, &units, &Cancel::new())?.ok_or("fixations carry gaze")?;
///
/// assert_eq!((gaze.values.len(), gaze.values.dim()), (units.units.len(), GAZE_WIDTH));
/// # Ok(())
/// # }
/// ```
pub fn gaze_features(
  view: &View,
  frame: &Frame,
  units: &UnitReadings,
  cancel: &Cancel,
) -> Result<Option<GazeFeatures>, VerdictError> {
  check_dataset(view, frame)?;

  if !has_gaze_route(frame) {
    return Ok(None);
  }

  cancel.check()?;

  let members = frame.unit_members()?;

  features(frame, units, &members, cancel).map(Some)
}

/// [`gaze_features`] for a caller that already holds the frame's unit members (`frame.unit_members()`), so they are
/// not computed again. The values are the same, bit for bit.
///
/// # Errors
///
/// As [`gaze_features`].
///
/// # Examples
///
/// ```no_run
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_store::{Cancel, Store};
/// use the_verdict::{Readings, gaze_features_from};
/// use the_view::{Epoch, Protocol, Signal, Split, View, testing};
///
/// let root = testing::tempdir()?;
/// let store = Store::open(root.path())?;
/// testing::reading_cohort(&store, "reading")?;
///
/// let view = View::open(&store, "reading")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
/// let masks = view.masks(&epochs, EventKind::Sentence)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
/// let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
///
/// let units = Readings::from_units(&view, &frame, &Cancel::new())?;
/// let members = frame.unit_members()?;
/// let gaze = gaze_features_from(&view, &frame, &units, &members, &Cancel::new())?;
///
/// assert!(gaze.is_some(), "fixations carry gaze");
/// # Ok(())
/// # }
/// ```
pub fn gaze_features_from(
  view: &View,
  frame: &Frame,
  units: &UnitReadings,
  members: &UnitMembers,
  cancel: &Cancel,
) -> Result<Option<GazeFeatures>, VerdictError> {
  check_dataset(view, frame)?;

  if !has_gaze_route(frame) {
    return Ok(None);
  }

  cancel.check()?;

  features(frame, units, members, cancel).map(Some)
}

/// Whether `frame` has a gaze route: its epochs are anchored on fixations, the only ones that carry gaze. It is what
/// decides whether [`gaze_features`] gives `Some`, and it reads no table.
#[must_use]
pub fn has_gaze_route(frame: &Frame) -> bool {
  frame.epochs().spec().anchor.name() == FIXATION
}

/// The features of a frame with a gaze route, from its unit members.
///
/// # Errors
///
/// As [`gaze_features`], the dataset check aside.
fn features(
  frame: &Frame,
  units: &UnitReadings,
  members: &UnitMembers,
  cancel: &Cancel,
) -> Result<GazeFeatures, VerdictError> {
  let rate = frame.rate_hz();

  count_words(frame, cancel)?;

  // One row per unit, each from its own members: split over the pool, collected in unit order.
  let rows: Vec<([f64; GAZE_WIDTH], u64)> = units
    .units
    .par_iter()
    .map(|&unit| {
      cancel.check()?;

      let held = members.of(unit);

      if held.is_empty() {
        return Err(VerdictError::Readings(format!(
          "unit {unit} holds no epoch of the frame"
        )));
      }

      Ok(unit_row(frame, held, rate))
    })
    .collect::<Result<_, VerdictError>>()?;

  let folded = rows.iter().map(|row| row.1).sum();
  let values = rows.iter().flat_map(|row| row.0).collect();

  Ok(GazeFeatures {
    values: Embeddings::new(values, GAZE_WIDTH)?,
    folded,
  })
}

/// One unit's row of [`GazeFeatures`] from its members `held` (epoch rows in word order) at `rate` Hz, and how many
/// of them lay at or past index [`GAZE_SLOTS`] and were folded into the last slot.
fn unit_row(frame: &Frame, held: &[u32], rate: f64) -> ([f64; GAZE_WIDTH], u64) {
  let mut row = [0.0; GAZE_WIDTH];
  let mut folded = 0;

  let durations: Vec<f64> = held
    .iter()
    .map(|&epoch| as_f64(frame.length(epoch).unwrap_or(0)) / rate)
    .collect();

  let count = as_f64(held.len());
  let words = f64::from(frame.unit_words(held[0]));

  // Sums in member order, so a unit's values are the same on any thread.
  let sum: f64 = durations.iter().sum();
  let mean = sum / count;
  let deviation = (durations.iter().map(|duration| (duration - mean).powi(2)).sum::<f64>() / count).sqrt();
  let min = durations.iter().copied().fold(f64::INFINITY, f64::min);
  let max = durations.iter().copied().fold(f64::NEG_INFINITY, f64::max);

  row[..8].copy_from_slice(&[
    count,
    words,
    if words > 0.0 { count / words } else { 0.0 },
    sum,
    mean,
    deviation,
    min,
    max,
  ]);

  let (presence, slots) = row[8..].split_at_mut(GAZE_SLOTS);

  for (&epoch, &duration) in held.iter().zip(&durations) {
    // An epoch without a word index (none, for a fixation) has no slot to mark.
    let Some(word) = frame.word_index(epoch) else {
      continue;
    };

    let word = word as usize;

    if word >= GAZE_SLOTS {
      folded += 1;
    }

    let slot = word.min(GAZE_SLOTS - 1);

    presence[slot] = 1.0;
    slots[slot] += duration;
  }

  (row, folded)
}
