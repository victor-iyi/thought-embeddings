//! `lens.labels`: who read what, for every row of a run's `train.embeddings`. The layout, the join and the mapped
//! reader live with the run's other artifacts (`the_runs::artifacts::labels`); this module re-exports them, and keys
//! them on the readings' version Verdict makes them at, so a caller names no version.

use the_store::{Artifact, Key, Outcome, Recipe, Store};
use the_verdict::READINGS_VERSION;

pub use the_runs::artifacts::labels::{
  COLUMNS, Dicts, LABELS_KIND, LABELS_SCHEMA, LABELS_VERSION, LabelRows, LabelSource, Labels, LabelsHead, NO_ROLE,
  NO_WORD, column,
};

use crate::LensError;

/// The recipe of the labels of `embeddings`, at the readings' version of this build.
///
/// # Errors
///
/// [`LensError::Runs`] when the parameters do not serialise.
///
/// # Examples
///
/// ```
/// use the_lens::labels::{LABELS_KIND, labels_recipe};
/// use the_store::Key;
///
/// let recipe = labels_recipe(Key::from_bytes([1; 32]))?;
/// assert_eq!((recipe.kind.as_str(), recipe.inputs.len()), (LABELS_KIND, 1));
/// # Ok::<(), the_lens::LensError>(())
/// ```
pub fn labels_recipe(embeddings: Key) -> Result<Recipe, LensError> {
  Ok(the_runs::artifacts::labels::labels_recipe(
    embeddings,
    READINGS_VERSION,
  )?)
}

/// Publishes `labels` as `lens.labels` (or finds them), and returns the artifact and whether it was made.
///
/// # Errors
///
/// [`LensError::Runs`] for the store's errors and a file that does not serialise.
///
/// # Examples
///
/// ```
/// use the_lens::labels::{COLUMNS, Dicts, Labels, LabelsHead, find_labels, publish_labels};
/// use the_store::{Key, Outcome, Store};
///
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let embeddings = Key::from_bytes([1; 32]);
/// let labels = Labels {
///   head: LabelsHead {
///     schema: "the.lens.labels/1".into(),
///     embeddings,
///     readings: Key::from_bytes([2; 32]),
///     dataset: vec!["demo".into()],
///     columns: COLUMNS.iter().map(|&name| name.to_owned()).collect(),
///     gaze: None,
///   },
///   rows: vec![[0, 2, 0, 0, 0, u32::MAX]].into(),
///   n_words: vec![3],
///   first_fixation: None,
///   sentence: None,
///   dicts: Dicts::default(),
/// };
///
/// let (_, outcome) = publish_labels(&store, &labels)?;
/// assert_eq!(outcome, Outcome::Created);
/// assert_eq!(find_labels(&store, embeddings)?, Some(labels));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn publish_labels(store: &Store, labels: &Labels) -> Result<(Artifact, Outcome), LensError> {
  Ok(the_runs::artifacts::labels::publish_labels(
    store,
    labels,
    READINGS_VERSION,
  )?)
}

/// The labels of `embeddings`, when the store holds them.
///
/// # Errors
///
/// As [`read_labels`], and the store's errors.
///
/// # Examples
///
/// See [`publish_labels`].
pub fn find_labels(store: &Store, embeddings: Key) -> Result<Option<Labels>, LensError> {
  Ok(the_runs::artifacts::labels::find_labels(
    store,
    embeddings,
    READINGS_VERSION,
  )?)
}

/// The labels a stored `lens.labels` holds, its rows mapped.
///
/// # Errors
///
/// [`LensError::Runs`] for a file of another schema, type or shape, or a missing file.
///
/// # Examples
///
/// See [`publish_labels`].
pub fn read_labels(artifact: &Artifact) -> Result<Labels, LensError> {
  Ok(the_runs::artifacts::labels::read_labels(artifact)?)
}
