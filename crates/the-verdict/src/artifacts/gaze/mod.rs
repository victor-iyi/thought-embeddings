//! The `verdict.gaze` artifact: a folded frame's gaze features ([`gaze_features`]) made once and kept, so every
//! scoring of a fold reads the same table.

#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};
use the_store::{Artifact, Cancel, Key, Outcome, Recipe, Store, producer};
use the_view::{Frame, View};

use super::{produce, read_json, write_bytes, write_json};
use the_view::UnitMembers;

use crate::{
  Embeddings, GazeFeatures, StoredUnitReadings, VerdictError, gaze_features, gaze_features_from, has_gaze_route,
};

/// The version of the `verdict.gaze` producer: bump it when the stored gaze bytes change.
pub const GAZE_VERSION: u32 = 2;

/// The values file: every value's bits, row-major, little-endian.
const VALUES: &str = "gaze.f64";

/// The shape file: what a reader checks the values against.
const SHAPE: &str = "gaze.json";

/// A frame's gaze features found or made: the artifact's key, whether this run made it, and the features.
#[derive(Clone, Debug)]
pub struct StoredGaze {
  /// The artifact's key.
  pub key: Key,
  /// [`Outcome::Hit`] when the store already held it.
  pub outcome: Outcome,
  /// The features, the same bits [`gaze_features`] gives.
  pub features: GazeFeatures,
}

/// The shape of a stored table, beside its values.
#[derive(Debug, Serialize, Deserialize)]
struct Shape {
  /// Values per row.
  width: usize,
  /// Rows: one per unit reading.
  rows: usize,
  /// Epochs folded into the last word slot.
  folded: u64,
}

// Raw bits keep every value exact (a NaN included) and let a hit read the table in one call; the JSON side file holds
// the shape a reader checks the values against.
/// The gaze features of `frame`'s unit readings `units` ([`gaze_features`]) as a store artifact, keyed on the view,
/// the folded frame (its id differs per fold) and the unit readings, or `None` when the frame has no gaze route.
///
/// The artifact holds `gaze.f64`, the values' bits row-major, and `gaze.json`, their width, rows and folded count. A
/// fold's training and its held-out evaluation then read one table, made once.
///
/// # Errors
///
/// [`VerdictError::Readings`] when `frame` was made over another dataset than `view`'s, the errors of
/// [`gaze_features`], [`VerdictError::Shape`] when a stored table's size disagrees with its shape file,
/// [`VerdictError::Cancelled`] when `cancel` fires (nothing is published) and [`VerdictError::Store`] when the store
/// fails.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_store::{Cancel, Outcome, Store};
/// use the_verdict::{stored_gaze, unit_readings};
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
/// let units = unit_readings(&store, &view, &frame, &Cancel::new())?;
///
/// let first = stored_gaze(&store, &view, &frame, &units, &Cancel::new())?.ok_or("fixations carry gaze")?;
/// let again = stored_gaze(&store, &view, &frame, &units, &Cancel::new())?.ok_or("fixations carry gaze")?;
///
/// assert_eq!((first.outcome, again.outcome), (Outcome::Created, Outcome::Hit));
/// assert_eq!(first.features, again.features);
/// # Ok(())
/// # }
/// ```
pub fn stored_gaze(
  store: &Store,
  view: &View,
  frame: &Frame,
  units: &StoredUnitReadings,
  cancel: &Cancel,
) -> Result<Option<StoredGaze>, VerdictError> {
  // The check `gaze_features` makes first, made here before the store is asked.
  if frame.epochs().dataset() != view.key() {
    return Err(VerdictError::Readings(format!(
      "the frame was made over dataset index {}, not {}",
      frame.epochs().dataset(),
      view.key()
    )));
  }

  if !has_gaze_route(frame) {
    return Ok(None);
  }

  let recipe = Recipe::new("verdict.gaze", producer!("the-verdict/gaze", GAZE_VERSION))
    .input(view.key())
    .input(frame.id())
    .input(units.key);

  stored_with(store, &recipe, || gaze_features(view, frame, &units.readings, cancel)).map(Some)
}

/// [`stored_gaze`] for word readings, each named by its epoch row: every reading's row is its one epoch's, its
/// fixation's duration and its word's fixation count, first fixation and total reading time, beside its sentence's
/// word count and the word's slot. Durations are the IR's, so a fixed window does not hide them. `None` when the frame
/// has no gaze route.
///
/// # Errors
///
/// As [`stored_gaze`].
///
/// # Examples
///
/// The test `word_gaze_is_each_epochs_own_row` in this module's tests makes and finds it.
pub fn stored_word_gaze(
  store: &Store,
  view: &View,
  frame: &Frame,
  units: &StoredUnitReadings,
  cancel: &Cancel,
) -> Result<Option<StoredGaze>, VerdictError> {
  if !has_gaze_route(frame) {
    return Ok(None);
  }

  let recipe = Recipe::new("verdict.gaze", producer!("the-verdict/gaze", GAZE_VERSION))
    .input(view.key())
    .input(frame.id())
    .input(units.key)
    .params(&"word")?;
  let members = UnitMembers::singletons(&units.readings.units);

  stored_with(store, &recipe, || {
    gaze_features_from(view, frame, &units.readings, &members, cancel)
  })
  .map(Some)
}

/// The gaze table of `recipe`, found in `store` or made by `build` and stored.
///
/// # Errors
///
/// [`VerdictError::NotApplicable`] when `build` finds no gaze route, its errors, and the store's.
fn stored_with(
  store: &Store,
  recipe: &Recipe,
  build: impl FnOnce() -> Result<Option<GazeFeatures>, VerdictError> + Send,
) -> Result<StoredGaze, VerdictError> {
  // A made table hands its value back, so it is not read again from the files just written.
  let mut made = None;
  let (artifact, outcome) = produce(store, recipe, |dir| {
    let features = build()?.ok_or_else(|| VerdictError::NotApplicable("the frame has no gaze route".into()))?;
    let values = features.values.as_slice();
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_bits().to_le_bytes()).collect();

    write_bytes(dir, VALUES, &bytes)?;
    write_json(
      dir,
      SHAPE,
      &Shape {
        width: features.values.dim(),
        rows: features.values.len(),
        folded: features.folded,
      },
    )?;
    made = Some(features);

    Ok(())
  })?;

  let features = if let Some(features) = made {
    features
  } else {
    read_table(&artifact)?
  };

  Ok(StoredGaze {
    key: artifact.key(),
    outcome,
    features,
  })
}

/// The table a stored `verdict.gaze` artifact holds, its values checked against its shape file.
///
/// # Errors
///
/// [`VerdictError::Shape`] when the values disagree with the shape file, and the store's errors for a missing file.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_store::{Cancel, Store};
/// use the_verdict::{read_gaze, stored_gaze, unit_readings};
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
/// let units = unit_readings(&store, &view, &frame, &Cancel::new())?;
///
/// let made = stored_gaze(&store, &view, &frame, &units, &Cancel::new())?.ok_or("fixations carry gaze")?;
/// let artifact = store.get(&made.key)?.ok_or("stored")?;
/// assert_eq!(read_gaze(&artifact)?, made.features);
/// # Ok(())
/// # }
/// ```
pub fn read_gaze(artifact: &Artifact) -> Result<GazeFeatures, VerdictError> {
  read_table(artifact)
}

/// The table a stored `verdict.gaze` artifact holds, its values checked against its shape file.
fn read_table(artifact: &Artifact) -> Result<GazeFeatures, VerdictError> {
  let shape: Shape = read_json(artifact, SHAPE)?;
  let path = artifact.path(VALUES)?;
  let bytes = std::fs::read(&path).map_err(|source| VerdictError::Io {
    path: path.clone(),
    source,
  })?;

  let want = shape
    .rows
    .checked_mul(shape.width)
    .and_then(|values| values.checked_mul(size_of::<f64>()));

  if want != Some(bytes.len()) {
    return Err(VerdictError::Shape(format!(
      "{} holds {} bytes, not {} rows of {} values",
      path.display(),
      bytes.len(),
      shape.rows,
      shape.width
    )));
  }

  let (values, _) = bytes.as_chunks::<8>();

  Ok(GazeFeatures {
    values: Embeddings::new(
      values.iter().map(|value| f64::from_le_bytes(*value)).collect(),
      shape.width,
    )?,
    folded: shape.folded,
  })
}
