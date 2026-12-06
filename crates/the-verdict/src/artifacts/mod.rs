//! The verdict's artifacts in the store: readings, per-query floor rankings and scorecards, each found again on a
//! rerun; and the layouts other crates' artifacts share with Verdict: the text vectors and piece counts
//! ([`text`]), and a held-out report ([`report`]).

mod floors;
mod gaze;
mod readings;
pub mod report;
mod scorecards;
pub mod text;

pub use floors::{CachedFloor, CachedFloors, FloorCache};
pub use gaze::{GAZE_VERSION, StoredGaze, read_gaze, stored_gaze, stored_word_gaze};
pub use readings::{
  StoredReadings, StoredUnitReadings, column_readings, frame_readings, scored_readings, unit_readings, word_readings,
};
pub use scorecards::{CachedScorecard, SCORECARD_VERSION, ScorecardRequest, cached_scorecard};
#[cfg(test)]
pub(crate) use scorecards::{cached_scorecard_counted, cached_scorecard_metered};

use std::path::Path;

use serde::Serialize;
use serde::de::DeserializeOwned;
use the_store::{Artifact, BoxError, Determinism, Outcome, Recipe, Store, StoreError};

use crate::VerdictError;

/// The version of the readings artifact's producer, bumped when it writes other bytes for the same inputs.
pub const READINGS_VERSION: u32 = 3;

/// The version of the floor artifact's producer, bumped when a floor ranks other values for the same inputs.
pub const FLOOR_VERSION: u32 = 5;

/// The artifact of `recipe`, found in `store` or made by `build` into an empty staging directory.
///
/// A build that returns [`VerdictError::Cancelled`] makes this return it too, with nothing published and the key free
/// for the rerun.
fn produce(
  store: &Store,
  recipe: &Recipe,
  build: impl FnOnce(&Path) -> Result<(), VerdictError> + Send,
) -> Result<(Artifact, Outcome), VerdictError> {
  let made = store.get_or_create(recipe, Determinism::Exact, |dir| {
    build(dir).map_err(|error| -> BoxError {
      // The store reports a producer's cancellation only when it is its own error type.
      if error.is_cancelled() {
        Box::new(StoreError::Cancelled)
      } else {
        Box::new(error)
      }
    })
  });

  match made {
    Ok(found) => Ok(found),
    // A failure of the build keeps its own type on the way out.
    Err(StoreError::Producer { source, .. }) => match source.downcast::<VerdictError>() {
      Ok(error) => Err(*error),
      Err(source) => Err(VerdictError::Store(StoreError::Producer {
        key: recipe.key(),
        source,
      })),
    },
    Err(error) => Err(error.into()),
  }
}

/// Writes `value` as compact JSON to `dir/name`.
///
/// The bytes are made whole first and written by one call that reports every failure, so a full disk never leaves a
/// truncated file to be published under the key.
fn write_json(dir: &Path, name: &str, value: &impl Serialize) -> Result<(), VerdictError> {
  write_bytes(dir, name, &to_json(dir, name, value)?)
}

/// `value` as compact JSON: the bytes [`write_json`] writes as `dir/name`.
fn to_json(dir: &Path, name: &str, value: &impl Serialize) -> Result<Vec<u8>, VerdictError> {
  serde_json::to_vec(value).map_err(|source| VerdictError::Json {
    path: dir.join(name),
    source,
  })
}

/// Writes `bytes` already made whole to `dir/name`, by one call that reports every failure.
fn write_bytes(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), VerdictError> {
  let path = dir.join(name);

  std::fs::write(&path, bytes).map_err(|source| VerdictError::Io { path, source })
}

/// Reads `name` of `artifact` as JSON, whole: parsing a slice is faster than parsing a stream.
fn read_json<T: DeserializeOwned>(artifact: &Artifact, name: &str) -> Result<T, VerdictError> {
  let path = artifact.path(name)?;
  let bytes = std::fs::read(&path).map_err(|source| VerdictError::Io {
    path: path.clone(),
    source,
  })?;

  serde_json::from_slice(&bytes).map_err(|source| VerdictError::Json { path, source })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn write_json_writes_the_compact_bytes_serde_makes() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let value = (vec![1.5_f64, -0.25], "floor", Some(3_u32));

    write_json(dir.path(), "value.json", &value)?;

    assert_eq!(
      std::fs::read(dir.path().join("value.json"))?,
      serde_json::to_vec(&value)?
    );

    Ok(())
  }

  #[test]
  fn write_json_reports_a_file_it_cannot_write() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;

    let error = write_json(&dir.path().join("missing"), "value.json", &1_u8);

    assert!(matches!(error, Err(VerdictError::Io { .. })), "{error:?}");

    Ok(())
  }
}
