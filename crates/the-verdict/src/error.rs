//! The typed errors every fallible call of the-verdict returns.

use std::path::PathBuf;

/// The side of a scoring an embedding row belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, the_store::Closed)]
#[closed(rename_all = "lowercase")]
pub enum EmbeddingSide {
  /// A query's row.
  Query,
  /// A candidate's row.
  Candidate,
}

/// Why a scoring, a floor, a statistic or a read could not give an answer.
///
/// # Examples
///
/// ```
/// use the_verdict::VerdictError;
///
/// let error = VerdictError::NothingScored { total: 4, excluded: 4 };
/// assert_eq!(error.to_string(), "no query could be scored: all 4 had no positive among their candidates");
///
/// let error = VerdictError::Readings("3 subjects but 4 readings".into());
/// assert_eq!(error.to_string(), "the readings do not agree: 3 subjects but 4 readings");
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VerdictError {
  /// The reading columns disagree: different lengths, an index past its name table, or a repeated name.
  #[error("the readings do not agree: {0}")]
  Readings(String),

  /// A gallery could not be built: a row out of range, or a spec that does not fit the constructor.
  #[error("the gallery cannot be built: {0}")]
  Gallery(String),

  /// Two arrays that must agree in shape do not (embeddings and rows, a score matrix and its gallery).
  #[error("the shapes do not match: {0}")]
  Shape(String),

  /// The rows a transform or a floor was fitted on include a scored query, or a held-out subject's reading in a
  /// train split.
  #[error("the fit saw the scored queries: {0}")]
  FitSawQueries(String),

  /// Embeddings to be scored hold NaN or infinity; scoring them would count each as a silent miss.
  #[error(
    "{count} {side} embedding rows hold NaN or infinity (the first is row {first}); drop them explicitly with \
     `Gallery::without_non_finite`, which counts them in the basis"
  )]
  NonFinite {
    /// Which side's rows.
    side: EmbeddingSide,
    /// How many rows of that side are not finite.
    count: usize,
    /// The first such row.
    first: u32,
  },

  /// The folds of a leave-one-subject-out summary were not scored on one basis.
  #[error("the folds disagree: {0}")]
  MixedFolds(String),

  /// A floor cannot run on this gallery or with these inputs.
  #[error("floor `{floor}` cannot run here: {reason}")]
  Floor {
    /// The floor, as it prints.
    floor: String,
    /// Why it cannot run.
    reason: String,
  },

  /// The kernel was handed a query with no positive candidate.
  #[error("a ranked query needs at least one positive candidate")]
  NoPositive,

  /// No query of the gallery could be scored: each lacked a candidate or a positive.
  #[error(
    "no query could be scored: {} had no positive among their candidates",
    if excluded == total { format!("all {total}") } else { format!("{excluded} of {total}") }
  )]
  NothingScored {
    /// The labelled queries offered.
    total: usize,
    /// The queries excluded for having no positive (or too few candidates).
    excluded: usize,
  },

  /// Rankings that a paired comparison joins were not computed on the same queries.
  #[error("paired rankings disagree on their queries: {0}")]
  Unpaired(String),

  /// A statistic does not apply to these inputs (too few items, no group with two members).
  #[error("this does not apply here: {0}")]
  NotApplicable(String),

  /// The caller cancelled the work; whatever finished is in the store.
  #[error("cancelled")]
  Cancelled,

  /// A view could not be read.
  #[error("cannot read the view this needs")]
  View(#[source] the_view::ViewError),

  /// The store failed to find, make or publish an artifact.
  #[error("the store cannot find, make or publish an artifact this needs")]
  Store(#[source] the_store::StoreError),

  /// A stored artifact or the value to store could not be read or written as JSON.
  #[error("cannot read or write {path} as JSON")]
  Json {
    /// The file.
    path: PathBuf,
    /// What was wrong with it.
    #[source]
    source: serde_json::Error,
  },

  /// A stored artifact could not be read or written.
  #[error("cannot read or write {path}")]
  Io {
    /// The file.
    path: PathBuf,
    /// What failed.
    #[source]
    source: std::io::Error,
  },

  /// An `.npz` archive could not be read.
  #[error("cannot read the archive {path}")]
  Npz {
    /// The archive.
    path: PathBuf,
    /// What was wrong with it.
    #[source]
    source: NpzError,
  },
}

/// What was wrong with an `.npz` archive or one of its `.npy` members.
///
/// # Examples
///
/// ```
/// use the_verdict::NpzError;
///
/// let error = NpzError::Missing("text_vectors".into());
/// assert_eq!(error.to_string(), "the archive has no array `text_vectors`");
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NpzError {
  /// The archive could not be read from disk.
  #[error("cannot read the archive from disk")]
  Io(#[from] std::io::Error),

  /// The bytes are not a zip archive, or a record in it is cut short or inconsistent.
  #[error("the file is not a readable zip archive: {0}")]
  Zip(String),

  /// The archive uses zip64 records, which numpy writes only past 4 GiB; refused rather than misread.
  #[error("the archive uses zip64 records, which this reader does not support")]
  Zip64,

  /// A member is compressed with a method other than stored (0) or deflate (8).
  #[error("member `{member}` uses compression method {method}; this reader reads only stored and deflate members")]
  Method {
    /// The member's name.
    member: String,
    /// Its zip compression method.
    method: u16,
  },

  /// The archive has no `content_id` column, so which readings share a text is unknown; a stimulus is never guessed
  /// from a task and a sentence index.
  #[error(
    "the archive has no `content_id` column, so it cannot say which readings share a text; export it again with \
     its exporter, which writes one"
  )]
  NoContentId,

  /// The archive has no member of that name.
  #[error("the archive has no array `{0}`")]
  Missing(String),

  /// A member is not a well-formed `.npy` array.
  #[error("array `{member}` is not a well-formed .npy array: {reason}")]
  Npy {
    /// The array's name.
    member: String,
    /// What was wrong with it.
    reason: String,
  },

  /// A member's dtype is one this reader does not decode.
  #[error(
    "array `{member}` has dtype `{descr}`, which this reader does not decode; it reads little-endian numbers, bool \
     and unicode"
  )]
  Dtype {
    /// The array's name.
    member: String,
    /// Its numpy type descriptor.
    descr: String,
  },
}

impl VerdictError {
  /// Whether this is a run stopped by its cancellation token.
  #[must_use]
  pub fn is_cancelled(&self) -> bool {
    matches!(self, Self::Cancelled)
  }
}

impl From<the_view::ViewError> for VerdictError {
  fn from(error: the_view::ViewError) -> Self {
    if error.is_cancelled() {
      Self::Cancelled
    } else {
      Self::View(error)
    }
  }
}

impl From<the_store::StoreError> for VerdictError {
  fn from(error: the_store::StoreError) -> Self {
    match error {
      the_store::StoreError::Cancelled => Self::Cancelled,
      other => Self::Store(other),
    }
  }
}
