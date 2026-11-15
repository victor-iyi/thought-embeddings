//! The `verdict.readings` artifact: a frame's readings, or any readings given as columns.

use serde::{Deserialize, Serialize};
use the_store::{Cancel, Key, Outcome, Recipe, Store, producer};
use the_view::{Frame, View};

use super::{READINGS_VERSION, produce, read_json, write_json};
use crate::{FrameReadings, Readings, VerdictError};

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
