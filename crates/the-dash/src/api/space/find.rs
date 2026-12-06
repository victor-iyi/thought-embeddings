//! Where a run's space lives in the store: the run's `train.embeddings` (as `the_runs` finds them for the run), its
//! `lens.labels` (by their recipe), and its projections and reports (by the pins `the lens` leaves). Nothing here
//! computes; every large file is a typed view of its mapping, through the readers of the crates that write them.

use the_lens::labels::{Labels, labels_recipe, read_labels};
use the_lens::pins::{LENS_PIN_PREFIX, projection_pin};
use the_lens::projection::{MappedProjection, Method};
use the_runs::artifacts::{MappedEmbeddings, find_embeddings};
use the_store::{Artifact, Key, Store};

use crate::api::ApiError;
use crate::error::DashError;

/// The role word of a pin for every row.
pub(super) const ALL_ROLES: &str = "all";

/// The roles a space page may ask for, test first: the one every read-out defaults to.
pub(super) const ROLES: [&str; 5] = ["test", "validation", "train", "calibration", ALL_ROLES];

/// A role word of a page as the lens names it: `None` for every row.
pub(super) fn lens_role(role: &str) -> Option<&str> {
  (role != ALL_ROLES).then_some(role)
}

/// What a lens pin of a run names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum LensPin {
  /// A projection: its role and method.
  Projection {
    /// The role.
    role: String,
    /// The method.
    method: String,
  },
  /// A report: its role.
  Report {
    /// The role.
    role: String,
  },
}

/// Every lens pin of `run`, read as what it names, in name order; a pin of another shape is left out.
///
/// # Errors
///
/// The store's errors.
pub(super) fn lens_pins(store: &Store, run: &Key) -> Result<Vec<(LensPin, Key)>, DashError> {
  let prefix = format!("{LENS_PIN_PREFIX}{run}.");

  Ok(
    store
      .pins_with_prefix(&prefix)?
      .into_iter()
      .filter_map(|(name, key)| {
        let rest = name.strip_prefix(&prefix)?;
        let parts: Vec<&str> = rest.split('.').collect();

        let pin = match parts.as_slice() {
          ["projection", role, method] => LensPin::Projection {
            role: (*role).to_owned(),
            method: (*method).to_owned(),
          },
          ["report", role] => LensPin::Report {
            role: (*role).to_owned(),
          },
          _ => return None,
        };

        Some((pin, key))
      })
      .collect(),
  )
}

/// A file of an artifact that is not the shape its kind promises, as a refusal naming both.
pub(super) fn malformed(artifact: &Artifact, what: &str) -> DashError {
  ApiError::NotFound(format!(
    "{} {} is malformed: {what}",
    artifact.manifest.recipe.kind,
    artifact.key()
  ))
  .into()
}

/// Row `row` of `vectors`, or a refusal naming the end.
///
/// # Errors
///
/// [`ApiError::BadRequest`] for a row past the end.
pub(super) fn row(vectors: &MappedEmbeddings, row: usize) -> Result<&[f32], DashError> {
  vectors
    .row(row)
    .ok_or_else(|| ApiError::BadRequest(format!("row {row} is past the embeddings' end")).into())
}

/// The labels of `embeddings` when the store holds them.
///
/// # Errors
///
/// A refusal for labels of another shape, and the store's errors.
pub(super) fn labels(store: &Store, embeddings: &Key) -> Result<Option<(Key, Labels)>, DashError> {
  let key = labels_recipe(*embeddings)?.key();

  let Some(artifact) = store.get(&key)? else {
    return Ok(None);
  };

  Ok(Some((key, read_labels(&artifact)?)))
}

/// The projection of `run`'s rows of `role` by `method`, by its pin; `None` when `the lens` has not made it.
///
/// # Errors
///
/// A refusal for a projection of another shape, and the store's errors.
pub(super) fn projection(
  store: &Store,
  run: &Key,
  role: &str,
  method: Method,
) -> Result<Option<MappedProjection>, DashError> {
  let Some(key) = store.pinned(&projection_pin(run, lens_role(role), method))? else {
    return Ok(None);
  };

  Ok(
    store
      .get(&key)?
      .map(|artifact| MappedProjection::open(&artifact))
      .transpose()?,
  )
}

/// The role asked for (`role` in the query): one of [`ROLES`], test when absent.
///
/// # Errors
///
/// [`ApiError::BadRequest`] for another word.
pub(super) fn role_param(request: &crate::http::request::Request) -> Result<&'static str, DashError> {
  let asked = request.param("role").filter(|role| !role.is_empty()).unwrap_or("test");

  ROLES
    .into_iter()
    .find(|&role| role == asked)
    .ok_or_else(|| ApiError::BadRequest(format!("the role `{asked}` is not one of {}", ROLES.join(", "))).into())
}

/// The method asked for (`method` in the query): one of [`Method::NAMES`], PCA when absent.
///
/// # Errors
///
/// [`ApiError::BadRequest`] for another word.
pub(super) fn method_param(request: &crate::http::request::Request) -> Result<Method, DashError> {
  let asked = request.param("method").filter(|method| !method.is_empty());

  asked.map_or(Ok(Method::default()), |asked| {
    Method::from_name(asked).ok_or_else(|| {
      ApiError::BadRequest(format!(
        "the method `{asked}` is not one of {}",
        Method::NAMES.join(", ")
      ))
      .into()
    })
  })
}

/// The run `id` names, its embeddings and their labels: what every read of a space starts from.
pub(super) struct Opened {
  /// The run.
  pub(super) run: Key,
  /// Its embeddings.
  pub(super) vectors: MappedEmbeddings,
  /// Their labels' key and labels.
  pub(super) labels: Option<(Key, Labels)>,
}

/// Opens run `id`'s space.
///
/// # Errors
///
/// [`ApiError::NotFound`] when the run has no embeddings yet; the errors of resolving the run and of the store.
pub(super) fn open(store: &Store, id: &str) -> Result<Opened, DashError> {
  let run = the_runs::list::resolve(store, id)?;
  let artifact = find_embeddings(store, &run, None)?.ok_or_else(|| {
    ApiError::NotFound(format!(
      "run {run} has no embeddings yet: they are written when it is scored"
    ))
  })?;
  let vectors = MappedEmbeddings::open(&artifact)?;
  let labels = labels(store, &vectors.key())?;

  Ok(Opened { run, vectors, labels })
}
