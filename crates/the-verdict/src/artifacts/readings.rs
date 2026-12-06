//! The `verdict.readings` artifact: a frame's readings per epoch or per unit, or any readings given as columns.

use serde::{Deserialize, Serialize};
use the_store::{Cancel, Key, Outcome, Recipe, Store, producer};
use the_view::{Frame, ReadRole, View};

use super::{READINGS_VERSION, produce, read_json, write_json};
use crate::frames::unit_readings_of;
use crate::{FrameReadings, Readings, UnitReadings, VerdictError};

/// The file of a stored readings artifact.
const FILE: &str = "readings.json";

/// A readings artifact found or made: its key, whether this run made it, and the readings with the roles of the
/// frame's fold.
#[derive(Clone, Debug)]
pub struct StoredReadings {
  /// The artifact's key.
  pub key: Key,
  /// [`Outcome::Hit`] when the store already held it.
  pub outcome: Outcome,
  /// The readings, with their epoch rows and roles.
  pub readings: FrameReadings,
}

/// The columns of a frame's readings that no fold changes: what the artifact stores.
#[derive(Serialize, Deserialize)]
struct Columns {
  /// The readings.
  readings: Readings,
  /// The epoch row of each reading, rising.
  rows: Vec<u32>,
}

/// The readings of `frame` as a store artifact, keyed on the frame without its fold.
///
/// The subject, task, stimulus and length of a reading do not depend on the fold, so every fold of one frame shares
/// one artifact; each reading's role is then read from the frame in memory. A rerun finds the artifact and reads no
/// recording, and a fold after the first reads none either.
///
/// # Errors
///
/// As [`Readings::from_frame`], plus [`VerdictError::Store`] when the store fails.
pub fn frame_readings(
  store: &Store,
  view: &View,
  frame: &Frame,
  cancel: &Cancel,
) -> Result<StoredReadings, VerdictError> {
  let recipe = Recipe::new("verdict.readings", producer!("the-verdict/readings", READINGS_VERSION))
    .input(frame.base_id())
    .input(frame.epochs().key());

  // A made artifact hands its value back, so it is not parsed again from the file just written.
  let mut made = None;
  let (artifact, outcome) = produce(store, &recipe, |dir| {
    let found = Readings::from_frame(view, frame, cancel)?;
    let columns = Columns {
      readings: found.readings,
      rows: found.rows,
    };

    write_json(dir, FILE, &columns)?;
    made = Some(columns);

    Ok(())
  })?;

  let columns: Columns = match made {
    Some(columns) => columns,
    None => read_json(&artifact, FILE)?,
  };
  let roles = columns.rows.iter().map(|&row| frame.role_of(row)).collect();

  Ok(StoredReadings {
    key: artifact.key(),
    outcome,
    readings: FrameReadings {
      readings: columns.readings,
      rows: columns.rows,
      roles,
    },
  })
}

/// Readings given as columns (from an `.npz`, say) as a store artifact, keyed on a digest of the columns.
///
/// A floor of these readings is then cached as one of a frame's is.
///
/// # Errors
///
/// [`VerdictError::Json`] or [`VerdictError::Store`] when the columns cannot be digested or the store fails.
pub fn column_readings(store: &Store, readings: &Readings) -> Result<(Key, Outcome), VerdictError> {
  let columns = serde_json::to_vec(readings.columns()).map_err(|source| VerdictError::Json {
    path: FILE.into(),
    source,
  })?;

  let recipe = Recipe::new("verdict.readings", producer!("the-verdict/readings", READINGS_VERSION))
    .params(&blake3::hash(&columns).to_hex().to_string())?;

  let (artifact, outcome) = produce(store, &recipe, |dir| {
    std::fs::write(dir.join(FILE), &columns).map_err(|source| VerdictError::Io {
      path: dir.join(FILE),
      source,
    })
  })?;

  Ok((artifact.key(), outcome))
}

/// A unit readings artifact found or made: its key, whether this run made it, and the readings with the roles of the
/// frame's fold.
#[derive(Clone, Debug)]
pub struct StoredUnitReadings {
  /// The artifact's key.
  pub key: Key,
  /// [`Outcome::Hit`] when the store already held it.
  pub outcome: Outcome,
  /// The readings, with their unit rows and roles.
  pub readings: UnitReadings,
}

/// The columns of a frame's unit readings that no fold changes: what the artifact stores.
#[derive(Serialize, Deserialize)]
struct UnitColumns {
  /// The readings.
  readings: Readings,
  /// The unit row of each reading, rising.
  units: Vec<u32>,
  /// The first member of each reading's unit, as an epoch row: where its role in a fold is read.
  firsts: Vec<u32>,
}

/// The unit readings of `frame` ([`Readings::from_units`]) as a store artifact, keyed on the frame without its fold
/// and on the masks that name its units, with the form `"unit"` so it shares nothing with [`frame_readings`].
///
/// Every fold of one frame and split shares one artifact; each reading's role is then read from the frame in memory.
///
/// # Errors
///
/// [`VerdictError::NotApplicable`] outside a fold, as [`Readings::from_units`] otherwise, plus
/// [`VerdictError::Store`] when the store fails.
pub fn unit_readings(
  store: &Store,
  view: &View,
  frame: &Frame,
  cancel: &Cancel,
) -> Result<StoredUnitReadings, VerdictError> {
  // The units are rows of the masks' units table: two unit kinds over one frame are two sets of readings.
  let masks = frame
    .reads()
    .into_iter()
    .find(|read| read.role == ReadRole::Masks)
    .ok_or_else(|| VerdictError::NotApplicable("a frame has units only inside a fold: fold it first".into()))?;

  let recipe = Recipe::new("verdict.readings", producer!("the-verdict/readings", READINGS_VERSION))
    .input(frame.base_id())
    .input(frame.epochs().key())
    .input(masks.key)
    .params(&"unit")?;

  // A made artifact hands its value back, so it is not parsed again from the file just written.
  let mut made = None;
  let (artifact, outcome) = produce(store, &recipe, |dir| {
    let (found, firsts) = unit_readings_of(view, frame, cancel)?;
    let columns = UnitColumns {
      readings: found.readings,
      units: found.units,
      firsts,
    };

    write_json(dir, FILE, &columns)?;
    made = Some(columns);

    Ok(())
  })?;

  let columns: UnitColumns = match made {
    Some(columns) => columns,
    None => read_json(&artifact, FILE)?,
  };
  let roles = columns.firsts.iter().map(|&row| frame.role_of(row)).collect();

  Ok(StoredUnitReadings {
    key: artifact.key(),
    outcome,
    readings: UnitReadings {
      readings: columns.readings,
      units: columns.units,
      roles,
    },
  })
}

// A fold leaves some units out on purpose (a unit with gaze but no neural samples, say): no model reads them and no
// score counts them. Its gallery-only units are never trained on; a held-out evaluation keeps them as candidates. Both
// depend on the fold, which the unit readings' key does not name, so the cut is keyed on that key, the folded frame
// and which units it keeps; a hit is one lookup.
/// `stored`, the unit readings of `frame` ([`unit_readings`]), with only the readings that have a role in the fold,
/// and its gallery-only readings ([`Frame::gallery_units`]) too when `gallery`. As it is when nothing else is there,
/// else those rows, in order, positions kept, as their own artifact.
///
/// # Errors
///
/// [`VerdictError::Readings`] for readings that do not cut, and [`VerdictError::Store`] when the store fails.
///
/// # Examples
///
/// ```no_run
/// use the_store::{Cancel, Store};
/// use the_verdict::artifacts::{scored_readings, unit_readings};
/// use the_view::{Frame, View};
///
/// fn scored(store: &Store, view: &View, folded: &Frame) -> Result<usize, the_verdict::VerdictError> {
///   let cancel = Cancel::new();
///   let cut = scored_readings(store, folded, unit_readings(store, view, folded, &cancel)?, true)?;
///   let gallery = folded.gallery_units();
///
///   assert!(cut.readings.units.iter().zip(&cut.readings.roles).all(|(unit, role)| {
///     role.is_some() || gallery.binary_search(unit).is_ok()
///   }));
///
///   Ok(cut.readings.units.len())
/// }
/// ```
pub fn scored_readings(
  store: &Store,
  frame: &Frame,
  stored: StoredUnitReadings,
  gallery: bool,
) -> Result<StoredUnitReadings, VerdictError> {
  let all = &stored.readings;
  let units = if gallery { frame.gallery_units() } else { &[] };
  let counts = |row: usize| all.roles[row].is_some() || units.binary_search(&all.units[row]).is_ok();

  if (0..all.units.len()).all(counts) {
    return Ok(stored);
  }

  let keep: Vec<usize> = (0..all.units.len()).filter(|&row| counts(row)).collect();
  let readings = all.rows(&keep)?;

  let recipe = Recipe::new("verdict.readings", producer!("the-verdict/readings", READINGS_VERSION))
    .input(stored.key)
    .input(frame.id())
    .params(&if gallery { "unit_scored_gallery" } else { "unit_scored" })?;
  let (artifact, outcome) = produce(store, &recipe, |dir| write_json(dir, FILE, &readings.readings))?;

  Ok(StoredUnitReadings {
    key: artifact.key(),
    outcome,
    readings,
  })
}

// A word-level run decodes every word epoch on its own: its readings are the frame's epochs, each named by its epoch
// row where a sentence-level run names a unit row, so everything that embeds and scores by those numbers reads both.
/// The word readings of `frame`, a folded frame of word epochs: one reading per epoch ([`frame_readings`]) that has a
/// role in the fold, or whose sentence is one of its gallery-only units when `gallery`, each named by its epoch row
/// in [`UnitReadings::units`].
///
/// As it is when every epoch is kept, else those rows, in order, as their own artifact.
///
/// # Errors
///
/// As [`frame_readings`], plus [`VerdictError::Readings`] for readings that do not cut.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_store::{Cancel, Store};
/// use the_verdict::artifacts::word_readings;
/// use the_view::{Epoch, Protocol, Signal, Split, View, testing};
///
/// let root = testing::tempdir()?;
/// let store = Store::open(root.path())?;
/// testing::cap_reading_cohort(&store, "readers", 1)?;
///
/// let kind = |name: &str| serde_json::from_value(serde_json::json!(name));
/// let view = View::open(&store, "readers")?;
/// let epochs = view.epochs(&Epoch::new(kind("word")?, "eeg"))?;
/// let masks = view.masks(&epochs, kind("sentence")?)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, kind("sentence")?))?;
/// let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
///
/// let words = word_readings(&store, &view, &frame, true, &Cancel::new())?;
/// let rows = &words.readings.units;
/// let sentences = the_verdict::artifacts::frame_readings(&store, &view, &frame, &Cancel::new())?;
///
/// assert_eq!(rows.len(), sentences.readings.rows.len(), "every epoch is kept");
/// assert_ne!(words.key, sentences.key, "yet the word readings are their own artifact");
///
/// assert!(rows.windows(2).all(|pair| pair[0] < pair[1]), "epoch rows, rising");
/// assert!(rows.iter().all(|&row| frame.word(row).is_some()), "each reading is a word epoch");
/// # Ok(())
/// # }
/// ```
pub fn word_readings(
  store: &Store,
  view: &View,
  frame: &Frame,
  gallery: bool,
  cancel: &Cancel,
) -> Result<StoredUnitReadings, VerdictError> {
  let stored = frame_readings(store, view, frame, cancel)?;

  // A word reading's stimulus is its word, not the sentence presented (its epoch's text); 0, unlabelled, for an
  // epoch of no one word. Each word is held out with its sentence: the split's stimulus of its unit, which the
  // honesty checks read.
  let rows = &stored.readings.rows;
  let mut columns = stored.readings.readings.columns().clone();
  columns.stimulus = rows.iter().map(|&row| frame.word(row).unwrap_or(0)).collect();
  let sentences = rows.iter().map(|&row| frame.unit_text(row).unwrap_or(0)).collect();

  let all = UnitReadings {
    readings: Readings::new(columns)?.with_unit_stimuli(sentences)?,
    units: stored.readings.rows,
    roles: stored.readings.roles,
  };
  let units = if gallery { frame.gallery_units() } else { &[] };
  let counts = |row: usize| {
    all.roles[row].is_some()
      || frame
        .unit(all.units[row])
        .is_some_and(|unit| units.binary_search(&unit).is_ok())
  };

  // Stored under a recipe of their own even when every epoch is kept: the frame's readings name sentences, these name
  // words, and a key names one content.
  let keep: Vec<usize> = (0..all.units.len()).filter(|&row| counts(row)).collect();
  let readings = if keep.len() == all.units.len() {
    all
  } else {
    all.rows(&keep)?
  };

  let recipe = Recipe::new("verdict.readings", producer!("the-verdict/readings", READINGS_VERSION))
    .input(stored.key)
    .input(frame.id())
    .params(&if gallery { "word_scored_gallery" } else { "word_scored" })?;
  let (artifact, outcome) = produce(store, &recipe, |dir| write_json(dir, FILE, &readings.readings))?;

  Ok(StoredUnitReadings {
    key: artifact.key(),
    outcome,
    readings,
  })
}
