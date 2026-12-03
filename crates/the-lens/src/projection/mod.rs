//! `lens.projection`: the rows of one role of a run's embeddings in three dimensions, for the eye. Exact PCA
//! ([`Pca`]) or UMAP ([`umap`]); either is a picture, not evidence, and its file says so.
//!
//! ```text
//! projection.json   { schema, embeddings, labels, method, params, role, rows, explained, caption }
//! points.npy        f32 [rows, 3]
//! rows.npy          u32 [rows]: each point's row in the embeddings
//! ```

mod pca;
pub mod umap;

use serde::{Deserialize, Serialize};
use the_store::{Artifact, Cancel, Closed, Determinism, Key, Npy, NpyWriter, Outcome, Recipe, Store, producer};

pub use self::pca::{BLOCK, COMPONENTS, CONVERGED, MAX_ROUNDS, Pca};
use crate::LensError;
use crate::files::{read_json, write_json};
use crate::space::Space;

/// The projection's kind.
pub const PROJECTION_KIND: &str = "lens.projection";

/// The schema `projection.json` names.
pub const PROJECTION_SCHEMA: &str = "the.lens.projection/1";

/// The version of the projection's producer.
pub const PROJECTION_VERSION: u32 = 1;

/// What every projection's file says of itself.
pub const CAPTION: &str = "a picture, not evidence: distances in three dimensions are not the space's";

/// `projection.json`.
const HEAD: &str = "projection.json";

/// `points.npy`.
const POINTS: &str = "points.npy";

/// `rows.npy`.
const ROWS: &str = "rows.npy";

/// How the rows are brought to three dimensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "lowercase")]
pub enum Method {
  /// The top three principal components: exact, linear.
  #[default]
  Pca,
  /// A UMAP layout of the cosine nearest-neighbour graph, started from the PCA.
  Umap,
}

/// What `projection.json` holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectionHead {
  /// [`PROJECTION_SCHEMA`].
  pub schema: String,
  /// The `train.embeddings` artifact.
  pub embeddings: Key,
  /// The `lens.labels` artifact.
  pub labels: Key,
  /// The method.
  pub method: Method,
  /// The method's parameters.
  pub params: serde_json::Value,
  /// The role whose rows are shown; `null` for every row.
  pub role: Option<String>,
  /// The points.
  pub rows: usize,
  /// For PCA, the share of variance each axis explains.
  pub explained: Option<[f32; COMPONENTS]>,
  /// [`CAPTION`].
  pub caption: String,
}

/// A projection: its head, each point's row in the embeddings, and the points.
#[derive(Clone, Debug, PartialEq)]
pub struct Projection {
  /// The head.
  pub head: ProjectionHead,
  /// Each point's row in the embeddings, rising.
  pub rows: Vec<u32>,
  /// Three values per point, row-major.
  pub points: Vec<f32>,
}

/// The recipe of a projection of `space`'s rows of `role` by `method` with `params`.
///
/// # Errors
///
/// [`LensError::Store`] when the parameters do not serialise.
///
/// # Examples
///
/// ```
/// use the_lens::projection::{Method, PROJECTION_KIND, projection_recipe};
/// use the_store::Key;
///
/// let recipe = projection_recipe(Key::from_bytes([1; 32]), Key::from_bytes([2; 32]), Method::Pca, Some("test"), &())?;
/// assert_eq!((recipe.kind.as_str(), recipe.inputs.len()), (PROJECTION_KIND, 2));
/// # Ok::<(), the_lens::LensError>(())
/// ```
pub fn projection_recipe(
  embeddings: Key,
  labels: Key,
  method: Method,
  role: Option<&str>,
  params: &impl Serialize,
) -> Result<Recipe, LensError> {
  Ok(
    Recipe::new(PROJECTION_KIND, producer!("the-lens/projection", PROJECTION_VERSION))
      .params(&serde_json::json!({ "method": method, "role": role, "params": params }))?
      .input(embeddings)
      .input(labels),
  )
}

/// The projection of `space`'s rows of `role` by `method`: found in the store, or computed and stored.
///
/// PCA fits on the rows shown (at most [`crate::space::MAX_SPACE_ROWS`], a seeded draw above it). UMAP runs on at
/// most [`umap::MAX_UMAP_ROWS`] of them, started from their PCA. A rerun finds the artifact and computes nothing.
///
/// # Errors
///
/// [`LensError::NotApplicable`] when the role has no rows; [`LensError::Cancelled`] when `cancel` fires; the store's
/// errors.
///
/// # Examples
///
/// ```
/// use the_lens::projection::{Method, project};
/// # use the_lens::space::Space;
/// # fn demo(store: &the_store::Store, space: &Space) -> Result<(), the_lens::LensError> {
/// let (projection, _) = project(store, space, Method::Pca, Some("test"), &the_store::Cancel::new())?;
/// assert_eq!(projection.points.len(), projection.rows.len() * 3);
/// # Ok(())
/// # }
/// ```
pub fn project(
  store: &Store,
  space: &Space,
  method: Method,
  role: Option<&str>,
  cancel: &Cancel,
) -> Result<(Projection, Outcome), LensError> {
  let params = match method {
    Method::Pca => serde_json::json!({ "max_rows": crate::space::MAX_SPACE_ROWS }),
    Method::Umap => serde_json::to_value(umap::UmapParams::default()).map_err(|source| LensError::Json {
      path: HEAD.into(),
      source,
    })?,
  };
  let recipe = projection_recipe(space.embeddings, space.labels_key, method, role, &params)?;

  // The work runs inside the store's producer, under the key's lock: a second caller of the same recipe waits for
  // this one and finds its artifact instead of computing it again.
  let mut made: Option<Projection> = None;
  let mut failed: Option<LensError> = None;

  let (artifact, outcome) = store
    .get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
      let projection = match compute(space, method, role, params, cancel) {
        Ok(projection) => projection,
        Err(error) => {
          let reason = error.to_string();
          failed = Some(error);

          return Err(reason.into());
        }
      };
      let count = projection.rows.len() as u64;
      let entries = vec![
        write_json(dir, HEAD, &projection.head)?,
        NpyWriter::write_array(dir, POINTS, &[count, COMPONENTS as u64], &projection.points)?,
        NpyWriter::write_array(dir, ROWS, &[count], &projection.rows)?,
      ];
      made = Some(projection);

      Ok(entries)
    })
    .map_err(|error| failed.take().unwrap_or_else(|| error.into()))?;

  let projection = match made {
    Some(projection) => projection,
    None => read_projection(&artifact)?,
  };

  Ok((projection, outcome))
}

/// Computes the projection of `space`'s rows of `role` by `method`, storing nothing.
fn compute(
  space: &Space,
  method: Method,
  role: Option<&str>,
  params: serde_json::Value,
  cancel: &Cancel,
) -> Result<Projection, LensError> {
  let rows = space.rows_of(role);

  if rows.is_empty() {
    return Err(LensError::NotApplicable(format!(
      "no row of role {} to project",
      role.unwrap_or("any")
    )));
  }

  cancel.check()?;

  let (rows, points, explained) = match method {
    Method::Pca => {
      let values = space.gather(&rows);
      let pca = Pca::fit(&values, space.dim)?;
      let explained = pca.explained.map(crate::as_f32);

      (rows, pca.project(&values, space.dim), Some(explained))
    }
    Method::Umap => {
      let rows = umap::bounded(&rows);
      let values = space.gather(&rows);

      (
        rows,
        umap::layout(&values, space.dim, &umap::UmapParams::default(), cancel)?,
        None,
      )
    }
  };

  Ok(Projection {
    head: ProjectionHead {
      schema: PROJECTION_SCHEMA.to_owned(),
      embeddings: space.embeddings,
      labels: space.labels_key,
      method,
      params,
      role: role.map(str::to_owned),
      rows: rows.len(),
      explained,
      caption: CAPTION.to_owned(),
    },
    rows: rows.iter().map(|&row| u32::try_from(row).unwrap_or(u32::MAX)).collect(),
    points: points.iter().map(|&value| crate::as_f32(value)).collect(),
  })
}

/// A stored `lens.projection`, mapped: its head read and checked, its points and rows typed views of their mappings.
///
/// # Examples
///
/// ```
/// use the_lens::projection::{MappedProjection, Method, project};
/// # use the_lens::space::Space;
/// # fn demo(store: &the_store::Store, space: &Space) -> Result<(), the_lens::LensError> {
/// let (made, _) = project(store, space, Method::Pca, Some("test"), &the_store::Cancel::new())?;
/// let recipe = the_lens::projection::projection_recipe(
///   space.embeddings, space.labels_key, Method::Pca, Some("test"), &made.head.params,
/// )?;
/// let artifact = store.get(&recipe.key())?.ok_or(the_lens::LensError::NotApplicable("gone".into()))?;
///
/// let mapped = MappedProjection::open(&artifact)?;
/// assert_eq!((mapped.rows(), mapped.points()), (&made.rows[..], &made.points[..]));
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct MappedProjection {
  /// The head.
  pub head: ProjectionHead,
  /// `points.npy`.
  points: Npy,
  /// `rows.npy`.
  rows: Npy,
  /// The artifact's key.
  key: Key,
}

impl MappedProjection {
  /// Reads the head of `artifact`, maps its arrays and checks schema, types and shapes.
  ///
  /// # Errors
  ///
  /// [`LensError::Malformed`] for a file of another schema, type or shape, and the errors of reading the head.
  ///
  /// # Examples
  ///
  /// See [`MappedProjection`].
  pub fn open(artifact: &Artifact) -> Result<Self, LensError> {
    let malformed = |reason: String| LensError::Malformed {
      key: artifact.key(),
      kind: PROJECTION_KIND,
      reason,
    };

    let head: ProjectionHead = read_json(artifact, HEAD)?;

    if head.schema != PROJECTION_SCHEMA {
      return Err(malformed(format!("schema {} is not {PROJECTION_SCHEMA}", head.schema)));
    }

    let points = artifact.npy(POINTS)?;
    let rows = artifact.npy(ROWS)?;
    let point_count = points
      .as_slice::<f32>()
      .map_err(|error| malformed(error.to_string()))?
      .len();
    let row_count = rows
      .as_slice::<u32>()
      .map_err(|error| malformed(error.to_string()))?
      .len();

    if point_count != row_count * COMPONENTS || row_count != head.rows {
      return Err(malformed(format!("{row_count} rows and {point_count} values")));
    }

    Ok(Self {
      head,
      points,
      rows,
      key: artifact.key(),
    })
  }

  /// The artifact's key.
  ///
  /// # Examples
  ///
  /// See [`MappedProjection`].
  #[must_use]
  pub const fn key(&self) -> Key {
    self.key
  }

  // `open` checked both types, so these views cannot fail; the empty slice is never seen.
  /// Three values per point, row-major.
  ///
  /// # Examples
  ///
  /// See [`MappedProjection`].
  #[must_use]
  pub fn points(&self) -> &[f32] {
    self.points.as_slice().unwrap_or(&[])
  }

  /// Each point's row in the embeddings, rising.
  ///
  /// # Examples
  ///
  /// See [`MappedProjection`].
  #[must_use]
  pub fn rows(&self) -> &[u32] {
    self.rows.as_slice().unwrap_or(&[])
  }
}

/// The projection a stored `lens.projection` holds.
///
/// # Errors
///
/// [`LensError::Malformed`] for a file of another schema, type or shape, and the store's errors.
///
/// # Examples
///
/// See [`project`].
pub fn read_projection(artifact: &Artifact) -> Result<Projection, LensError> {
  let mapped = MappedProjection::open(artifact)?;

  Ok(Projection {
    rows: mapped.rows().to_vec(),
    points: mapped.points().to_vec(),
    head: mapped.head,
  })
}
