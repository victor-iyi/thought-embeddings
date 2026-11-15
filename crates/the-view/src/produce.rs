//! Producing a view's artifact in the store, with a cancellation kept as itself.

use std::path::Path;

use the_store::{Artifact, Determinism, FileEntry, Outcome, Recipe, Store};

use crate::error::{ViewError, box_error};

/// The artifact of `recipe`, found in `store` or made by `build` into an empty staging directory.
///
/// A build that returns [`ViewError::Cancelled`] makes this return it too, with nothing published and the key free
/// for the rerun.
///
/// # Errors
///
/// The error of `build`, and [`ViewError::Store`] if the store fails.
pub(crate) fn produce(
  store: &Store,
  recipe: &Recipe,
  build: impl FnOnce(&Path) -> Result<Vec<FileEntry>, ViewError> + Send,
) -> Result<(Artifact, Outcome), ViewError> {
  Ok(store.get_or_create_prehashed(recipe, Determinism::Exact, |dir| build(dir).map_err(box_error))?)
}
