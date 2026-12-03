//! [`GazeFeatures`]: what gaze alone says about each unit reading (which words have EEG, how many epochs, how long
//! each fixation lasted, how often and how long each word was fixated), read from the frame's tables and the IR's
//! events and extents, never from a sample.

use std::collections::HashMap;

use rayon::prelude::*;
use the_store::Cancel;
use the_view::{Frame, UnitMembers, View};

use super::units::UnitReadings;
use super::{check_dataset, count_words};
use crate::stats::as_f64;
use crate::{Embeddings, VerdictError};

/// Word slots of [`GazeFeatures`]: a unit's words from this index on fold into the last slot.
pub const GAZE_SLOTS: usize = 64;

/// Summaries at the head of a [`GazeFeatures`] row, before the word slots.
pub const GAZE_SUMMARIES: usize = 11;

/// Values per unit of [`GazeFeatures`]: the summaries, then a presence flag and a reading time per word slot.
pub const GAZE_WIDTH: usize = GAZE_SUMMARIES + 2 * GAZE_SLOTS;

/// The name THE-IR gives the fixation event kind: only epochs anchored on fixations carry gaze.
const FIXATION: &str = "fixation";

/// What gaze alone says about each unit reading, one row per reading of a [`UnitReadings`], in its unit order.
///
/// A row holds, in order: the count of members (epochs), the unit's word count as written, members over words (0
/// when the word count is 0); the sum, mean, population deviation, minimum and maximum of the members' fixation
/// durations in seconds; the mean over members of their word's first fixation duration, fixation count and total
/// reading time; then for each of [`GAZE_SLOTS`] word slots a presence flag (1 when an epoch lies on that word), and
/// then for each slot its word's total reading time. A word at or past index [`GAZE_SLOTS`] folds into the last slot
/// (presence 1, reading times added) and is counted in `folded`.
///
/// Note:
///     A fixation's duration is its own extent in the IR, not its epoch's length: under a fixed window every epoch
///     has the same length, and a floor read from it would say only where a word sits. A word's measures count every
///     fixation the IR gives that word, the ones no epoch was cut from included.
#[derive(Clone, Debug, PartialEq)]
pub struct GazeFeatures {
  /// The values: one row of [`GAZE_WIDTH`] per unit reading.
  pub values: Embeddings,
  /// How many epochs lay on a word at or past index [`GAZE_SLOTS`], folded into the last slot.
  pub folded: u64,
}

/// What gaze alone says about each unit reading of `units`: which words have an epoch, how many epochs, how long each
/// fixation lasted and how each word was read, from the frame's tables (its unit members, word indexes and word
/// counts) and the IR's events and extents ([`Frame::anchor_facts`]). No EEG sample is read.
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
  count_words(frame, cancel)?;

  let facts = gazed(frame, units, members)?;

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

      Ok(unit_row(frame, held, &facts))
    })
    .collect::<Result<_, VerdictError>>()?;

  let folded = rows.iter().map(|row| row.1).sum();
  let values = rows.iter().flat_map(|row| row.0).collect();

  Ok(GazeFeatures {
    values: Embeddings::new(values, GAZE_WIDTH)?,
    folded,
  })
}

/// One member epoch's gaze, from [`Frame::anchor_facts`]: its fixation's duration and its word's readings.
#[derive(Clone, Copy, Debug, Default)]
struct Gazed {
  /// The fixation's duration, in seconds.
  duration: f64,
  /// The word's first fixation's duration, in seconds.
  first: f64,
  /// How many fixations the word has.
  count: f64,
  /// The word's total reading time: every fixation on it, in seconds.
  total: f64,
  /// The word's event: one word's reading time is added once to its slot.
  word: Option<(usize, i64)>,
}

/// Each member epoch of `units`' gaze, by frame row: read once per epoch from the IR through the frame.
///
/// # Errors
///
/// [`VerdictError::View`] when a recording's tables do not read, and [`VerdictError::Readings`] for an epoch the
/// frame does not hold or whose fixation has no duration: a floor never stands in a window's length for one.
fn gazed(frame: &Frame, units: &UnitReadings, members: &UnitMembers) -> Result<HashMap<u32, Gazed>, VerdictError> {
  let mut rows: Vec<u32> = units
    .units
    .iter()
    .flat_map(|&unit| members.of(unit).iter().copied())
    .collect();
  rows.sort_unstable();
  rows.dedup();

  let facts = frame.anchor_facts(&rows).map_err(VerdictError::View)?;

  rows
    .iter()
    .zip(facts)
    .map(|(&row, facts)| {
      let facts = facts.ok_or_else(|| VerdictError::Readings(format!("epoch {row} is not the frame's")))?;
      let missing = || VerdictError::Readings(format!("epoch {row}'s fixation has no duration in the IR"));

      if facts.seconds.is_nan() {
        return Err(missing());
      }

      let gaze = match facts.word {
        Some(word) if word.first.is_nan() => return Err(missing()),
        Some(word) => Gazed {
          duration: facts.seconds,
          first: word.first,
          count: f64::from(word.count),
          total: word.total,
          word: Some(word.word),
        },
        // A fixation on no word stands for itself.
        None => Gazed {
          duration: facts.seconds,
          first: facts.seconds,
          count: 1.0,
          total: facts.seconds,
          word: None,
        },
      };

      Ok((row, gaze))
    })
    .collect()
}

/// One unit's row of [`GazeFeatures`] from its members `held` (epoch rows in word order) and every epoch's `facts`,
/// and how many of them lay at or past index [`GAZE_SLOTS`] and were folded into the last slot.
fn unit_row(frame: &Frame, held: &[u32], facts: &HashMap<u32, Gazed>) -> ([f64; GAZE_WIDTH], u64) {
  let mut row = [0.0; GAZE_WIDTH];
  let mut folded = 0;

  // Every member was looked up by `gazed`, which failed on any it could not read.
  let of = |epoch: u32| facts.get(&epoch).copied().unwrap_or_default();
  let durations: Vec<f64> = held.iter().map(|&epoch| of(epoch).duration).collect();

  let count = as_f64(held.len());
  let words = f64::from(frame.unit_words(held[0]));

  // Sums in member order, so a unit's values are the same on any thread.
  let sum: f64 = durations.iter().sum();
  let mean = sum / count;
  let deviation = (durations.iter().map(|duration| (duration - mean).powi(2)).sum::<f64>() / count).sqrt();
  let min = durations.iter().copied().fold(f64::INFINITY, f64::min);
  let max = durations.iter().copied().fold(f64::NEG_INFINITY, f64::max);
  let average = |pick: fn(&Gazed) -> f64| held.iter().map(|&epoch| pick(&of(epoch))).sum::<f64>() / count;

  row[..GAZE_SUMMARIES].copy_from_slice(&[
    count,
    words,
    if words > 0.0 { count / words } else { 0.0 },
    sum,
    mean,
    deviation,
    min,
    max,
    average(|fact| fact.first),
    average(|fact| fact.count),
    average(|fact| fact.total),
  ]);

  let (presence, slots) = row[GAZE_SUMMARIES..].split_at_mut(GAZE_SLOTS);
  let mut counted: Vec<(usize, i64)> = Vec::new();

  for &epoch in held {
    // An epoch without a word index (none, for a fixation) has no slot to mark.
    let Some(word) = frame.word_index(epoch) else {
      continue;
    };

    let word = word as usize;

    if word >= GAZE_SLOTS {
      folded += 1;
    }

    let slot = word.min(GAZE_SLOTS - 1);
    let fact = of(epoch);

    presence[slot] = 1.0;

    // A word's reading time is added once, however many of its fixations are members.
    match fact.word {
      Some(id) if counted.contains(&id) => {}
      Some(id) => {
        counted.push(id);
        slots[slot] += fact.total;
      }
      None => slots[slot] += fact.duration,
    }
  }

  (row, folded)
}
