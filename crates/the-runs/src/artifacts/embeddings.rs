//! The held-out embeddings of a finished run: one row per reading, with its unit and role, written and read here.

use the_store::{Artifact, Determinism, Key, NpyWriter, Outcome, Store};

use super::keys::{EMBEDDINGS_KIND, embeddings_recipe};
use super::produce;
use crate::error::RunsError;

/// Each row's unit, `u32`.
const UNITS: &str = "units.npy";

/// Each row's role code, `u8`.
const ROLES: &str = "roles.npy";

/// The rows, `[rows, dim]` f32.
const VECTORS: &str = "vectors.npy";

/// The role code of a row whose reading has no role in the fold; any other code is the role's index.
pub const NO_ROLE: u8 = u8::MAX;

/// A stored `train.embeddings`, as [`publish_embeddings`] wrote it.
#[derive(Clone, Debug, PartialEq)]
pub struct Embeddings {
  /// Each row's unit.
  pub units: Vec<u32>,
  /// Each row's role code: [`NO_ROLE`], else the role's index.
  pub roles: Vec<u8>,
  /// Values per row.
  pub dim: usize,
  /// The rows, row-major.
  pub vectors: Vec<f32>,
}

/// Publishes `vectors` (`units.len()` rows of `dim` floats) with each row's unit and role code ([`NO_ROLE`], else the
/// role's index), as `units.npy`, `roles.npy` and `vectors.npy`.
///
/// # Errors
///
/// [`RunsError::Malformed`] when the lengths disagree, and the store's errors.
pub fn publish_embeddings(
  store: &Store,
  run: &Key,
  epoch: &str,
  units: &[u32],
  roles: &[u8],
  vectors: &[f32],
  dim: usize,
) -> Result<(Artifact, Outcome), RunsError> {
  let recipe = embeddings_recipe(run, epoch)?;

  if roles.len() != units.len() || units.len().checked_mul(dim) != Some(vectors.len()) {
    return Err(RunsError::Malformed {
      key: recipe.key(),
      kind: EMBEDDINGS_KIND,
      reason: format!(
        "{} units, {} roles and {} values do not make rows of {dim}",
        units.len(),
        roles.len(),
        vectors.len()
      ),
    });
  }

  let rows = units.len() as u64;
  let width = dim as u64;

  produce(store, &recipe, Determinism::Recipe, move |dir| {
    Ok(vec![
      NpyWriter::write_array(dir, UNITS, &[rows], units)?,
      NpyWriter::write_array(dir, ROLES, &[rows], roles)?,
      NpyWriter::write_array(dir, VECTORS, &[rows, width], vectors)?,
    ])
  })
}

/// The rows a stored `train.embeddings` holds, with each row's unit and role code.
///
/// # Errors
///
/// [`RunsError::Malformed`] for a file of another type or shape, or lengths that disagree, and the store's errors
/// for a file that is missing.
pub fn read_embeddings(artifact: &Artifact) -> Result<Embeddings, RunsError> {
  let malformed = |reason: String| RunsError::Malformed {
    key: artifact.key(),
    kind: EMBEDDINGS_KIND,
    reason,
  };

  let units = artifact.npy(UNITS)?;
  let roles = artifact.npy(ROLES)?;
  let vectors = artifact.npy(VECTORS)?;

  let units = units
    .as_slice::<u32>()
    .map_err(|error| malformed(error.to_string()))?
    .to_vec();
  let roles = roles
    .as_slice::<u8>()
    .map_err(|error| malformed(error.to_string()))?
    .to_vec();
  let dim = match vectors.shape() {
    &[_, dim] => usize::try_from(dim).map_err(|error| malformed(error.to_string()))?,
    _ => return Err(malformed(format!("{VECTORS} is not two dimensional"))),
  };
  let vectors = vectors
    .as_slice::<f32>()
    .map_err(|error| malformed(error.to_string()))?
    .to_vec();

  if roles.len() != units.len() || units.len().checked_mul(dim) != Some(vectors.len()) {
    return Err(malformed(format!(
      "{} units, {} roles and {} values do not make rows of {dim}",
      units.len(),
      roles.len(),
      vectors.len()
    )));
  }

  Ok(Embeddings {
    units,
    roles,
    dim,
    vectors,
  })
}
