//! The held-out embeddings of a finished run: one row per reading, with its unit and role, written and read here.

use the_store::{Artifact, Determinism, Key, Npy, NpyWriter, Outcome, Store};

use super::keys::{EMBEDDINGS_KIND, RUN_KIND, embeddings_recipe};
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

/// A stored `train.embeddings`, mapped: each file is a typed view of its mapping, checked for type and shape once.
///
/// # Examples
///
/// ```
/// use the_runs::artifacts::{MappedEmbeddings, publish_embeddings};
/// use the_store::{Key, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let (artifact, _) = publish_embeddings(&store, &Key::from_bytes([1; 32]), "e", &[7, 9], &[0, 2], &[1.0, 0.0, 0.0, 1.0], 2)?;
///
/// let mapped = MappedEmbeddings::open(&artifact)?;
/// assert_eq!((mapped.len(), mapped.dim(), mapped.row(1)), (2, 2, Some(&[0.0_f32, 1.0][..])));
/// assert_eq!((mapped.units(), mapped.roles()), (&[7_u32, 9][..], &[0_u8, 2][..]));
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct MappedEmbeddings {
  /// `units.npy`.
  units: Npy,
  /// `roles.npy`.
  roles: Npy,
  /// `vectors.npy`.
  vectors: Npy,
  /// Values per row.
  dim: usize,
  /// The artifact's key.
  key: Key,
}

impl MappedEmbeddings {
  /// Maps the files of `artifact` and checks their types and shapes.
  ///
  /// # Errors
  ///
  /// [`RunsError::Malformed`] for a file of another type or shape, or lengths that disagree, and the store's errors
  /// for a file that is missing.
  ///
  /// # Examples
  ///
  /// See [`MappedEmbeddings`].
  pub fn open(artifact: &Artifact) -> Result<Self, RunsError> {
    let malformed = |reason: String| RunsError::Malformed {
      key: artifact.key(),
      kind: EMBEDDINGS_KIND,
      reason,
    };

    let units = artifact.npy(UNITS)?;
    let roles = artifact.npy(ROLES)?;
    let vectors = artifact.npy(VECTORS)?;

    let dim = match vectors.shape() {
      &[_, dim] => usize::try_from(dim).map_err(|error| malformed(error.to_string()))?,
      _ => return Err(malformed(format!("{VECTORS} is not two dimensional"))),
    };
    let (unit_count, role_count, value_count) = (
      units
        .as_slice::<u32>()
        .map_err(|error| malformed(error.to_string()))?
        .len(),
      roles
        .as_slice::<u8>()
        .map_err(|error| malformed(error.to_string()))?
        .len(),
      vectors
        .as_slice::<f32>()
        .map_err(|error| malformed(error.to_string()))?
        .len(),
    );

    if dim == 0 || role_count != unit_count || unit_count.checked_mul(dim) != Some(value_count) {
      return Err(malformed(format!(
        "{unit_count} units, {role_count} roles and {value_count} values do not make rows of {dim}"
      )));
    }

    Ok(Self {
      units,
      roles,
      vectors,
      dim,
      key: artifact.key(),
    })
  }

  /// The artifact's key.
  ///
  /// # Examples
  ///
  /// See [`MappedEmbeddings`].
  #[must_use]
  pub const fn key(&self) -> Key {
    self.key
  }

  /// Values per row.
  ///
  /// # Examples
  ///
  /// See [`MappedEmbeddings`].
  #[must_use]
  pub const fn dim(&self) -> usize {
    self.dim
  }

  /// The number of rows.
  ///
  /// # Examples
  ///
  /// See [`MappedEmbeddings`].
  #[must_use]
  pub fn len(&self) -> usize {
    self.units().len()
  }

  /// Whether there are no rows.
  ///
  /// # Examples
  ///
  /// See [`MappedEmbeddings`].
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  // `open` checked every type, so these views cannot fail; the empty slice is never seen.
  /// Each row's unit.
  ///
  /// # Examples
  ///
  /// See [`MappedEmbeddings`].
  #[must_use]
  pub fn units(&self) -> &[u32] {
    self.units.as_slice().unwrap_or(&[])
  }

  /// Each row's role code: [`NO_ROLE`], else the role's index.
  ///
  /// # Examples
  ///
  /// See [`MappedEmbeddings`].
  #[must_use]
  pub fn roles(&self) -> &[u8] {
    self.roles.as_slice().unwrap_or(&[])
  }

  /// Every value, row-major.
  ///
  /// # Examples
  ///
  /// See [`MappedEmbeddings`].
  #[must_use]
  pub fn vectors(&self) -> &[f32] {
    self.vectors.as_slice().unwrap_or(&[])
  }

  /// Row `row`'s values; `None` past the end.
  ///
  /// # Examples
  ///
  /// See [`MappedEmbeddings`].
  #[must_use]
  pub fn row(&self, row: usize) -> Option<&[f32]> {
    self.vectors().get(row * self.dim..(row + 1) * self.dim)
  }
}

/// The rows a stored `train.embeddings` holds, with each row's unit and role code, copied out of the store.
///
/// # Errors
///
/// As [`MappedEmbeddings::open`].
///
/// # Examples
///
/// ```
/// use the_runs::artifacts::{publish_embeddings, read_embeddings};
/// use the_store::{Key, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let (artifact, _) = publish_embeddings(&store, &Key::from_bytes([1; 32]), "e", &[7], &[0], &[0.5, 0.25], 2)?;
///
/// assert_eq!(read_embeddings(&artifact)?.vectors, [0.5, 0.25]);
/// # Ok(())
/// # }
/// ```
pub fn read_embeddings(artifact: &Artifact) -> Result<Embeddings, RunsError> {
  let mapped = MappedEmbeddings::open(artifact)?;

  Ok(Embeddings {
    units: mapped.units().to_vec(),
    roles: mapped.roles().to_vec(),
    dim: mapped.dim,
    vectors: mapped.vectors().to_vec(),
  })
}

// A run's embeddings are keyed by a numerics epoch. The run's own record names the epoch it trained under; a reader
// that re-embedded it under a later one passes that as `current`. One lookup, so every reader finds the same rows.
/// The stored `train.embeddings` of `run`: keyed by the epoch of the run's record, else by `current`; `None` when the
/// store holds no run record under `run` or no embeddings under either key.
///
/// # Errors
///
/// The store's errors.
///
/// # Examples
///
/// ```
/// use the_runs::artifacts::find_embeddings;
/// use the_store::{Key, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
///
/// assert!(find_embeddings(&store, &Key::from_bytes([1; 32]), None)?.is_none());
/// # Ok(())
/// # }
/// ```
pub fn find_embeddings(store: &Store, run: &Key, current: Option<&str>) -> Result<Option<Artifact>, RunsError> {
  let Some(manifest) = store.manifest(run)? else {
    return Ok(None);
  };

  if manifest.recipe.kind != RUN_KIND {
    return Ok(None);
  }

  let own = manifest.recipe.producer.closure.as_str();
  let epochs = std::iter::once(own).chain(current.filter(|&epoch| epoch != own));

  for epoch in epochs {
    if let Some(found) = store.get(&embeddings_recipe(run, epoch)?.key())?
      && found.manifest.recipe.kind == EMBEDDINGS_KIND
    {
      return Ok(Some(found));
    }
  }

  Ok(None)
}
