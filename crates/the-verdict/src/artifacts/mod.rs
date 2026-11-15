//! The verdict's artifacts in the store: readings, per-query floor rankings and scorecards, each found again on a
//! rerun.

mod floors;
mod readings;
mod scorecards;

pub use floors::{CachedFloor, CachedFloors, FloorCache};
pub use readings::{StoredReadings, column_readings, frame_readings};
pub use scorecards::{CachedScorecard, SCORECARD_VERSION, ScorecardRequest, cached_scorecard};

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use serde::Serialize;
use serde::de::DeserializeOwned;
use the_store::{Artifact, BoxError, Determinism, Outcome, Recipe, Store, StoreError};

use crate::VerdictError;

/// The version of the readings artifact's producer, bumped when it writes other bytes for the same inputs.
pub const READINGS_VERSION: u32 = 2;

/// The version of the floor artifact's producer, bumped when a floor ranks other values for the same inputs.
pub const FLOOR_VERSION: u32 = 2;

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
fn write_json(dir: &Path, name: &str, value: &impl Serialize) -> Result<(), VerdictError> {
  let path = dir.join(name);
  let file = File::create(&path).map_err(|source| VerdictError::Io {
    path: path.clone(),
    source,
  })?;

  serde_json::to_writer(BufWriter::new(file), value).map_err(|source| VerdictError::Json { path, source })
}

/// Reads `name` of `artifact` as JSON.
fn read_json<T: DeserializeOwned>(artifact: &Artifact, name: &str) -> Result<T, VerdictError> {
  let path = artifact.path(name)?;
  let file = File::open(&path).map_err(|source| VerdictError::Io {
    path: path.clone(),
    source,
  })?;

  serde_json::from_reader(BufReader::new(file)).map_err(|source| VerdictError::Json { path, source })
}
