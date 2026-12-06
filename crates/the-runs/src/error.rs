//! The errors of runs on disk: one enum, [`RunsError`], for everything this crate can report.

use std::path::{Path, PathBuf};

use the_store::{Key, StoreError};

use crate::control::Request;

/// Everything that can go wrong while a run is written to or read from disk.
///
/// Every variant that concerns a file carries its path. The store's own errors pass through as
/// [`RunsError::Store`].
///
/// # Examples
///
/// ```
/// use the_runs::RunsError;
///
/// let error = RunsError::UnknownRun { id: "nope".into() };
/// assert_eq!(
///   error.to_string(),
///   "no run is known as `nope`: give a run key, a unique prefix of one, a run's name or `PLAN#index`"
/// );
///
/// let error = RunsError::Io { path: "live/x.json".into(), source: std::io::Error::other("disk full") };
/// assert_eq!(error.to_string(), "cannot read or write live/x.json");
/// assert_eq!(the_store::WithCauses(&error).to_string(), "cannot read or write live/x.json: disk full");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum RunsError {
  /// The store failed: a read, a publish, a lock or a move.
  #[error(transparent)]
  Store(#[from] StoreError),
  /// A file of the live area or of an artifact could not be read or written.
  #[error("cannot read or write {}", path.display())]
  Io {
    /// The file or folder concerned.
    path: PathBuf,
    /// What the operating system said.
    source: std::io::Error,
  },
  /// A JSON file or line does not read as what it should hold.
  #[error("{} does not read as the JSON it should hold", path.display())]
  Json {
    /// The file concerned (for a line, its file).
    path: PathBuf,
    /// What the parser said.
    source: serde_json::Error,
  },
  /// An event could not be written as JSON.
  #[error("cannot write an event as JSON")]
  Encode(#[source] serde_json::Error),
  /// One event line passed the bound every line of the journal keeps.
  #[error("an event line of {bytes} bytes is longer than the limit of {limit} bytes; write a smaller event")]
  LineTooLong {
    /// The line's size, newline included.
    bytes: usize,
    /// The bound.
    limit: usize,
  },
  /// A scalar name outside the closed set of training diagnostics.
  #[error(
    "`{0}` is not a training diagnostic: a scalar is named `loss/*`, `lr`, `grad/*`, `scale`, `time/*` or `batch/*`"
  )]
  ScalarName(String),
  /// A score was handed to [`EventSink::emit`](crate::journal::EventSink::emit), which writes no score.
  #[error("a score is written only by `EventSink::score`, with its scorecard's key")]
  ScoreThroughEmit,
  /// A scorecard's JSON lacks what every metric must carry.
  #[error("the scorecard lacks what a score must carry: {0}")]
  Card(String),
  /// The journal's writer thread stopped, or failed to write.
  #[error("the journal's writer stopped: {0}")]
  Writer(String),
  /// A stretch with no event was handed to a seal.
  #[error("stretch {ordinal} holds no event, and a segment closes at least one")]
  EmptyStretch {
    /// The ordinal the segment would have taken.
    ordinal: u64,
  },
  /// Another writer sealed after the same segment in this store, although this attempt holds the run's lock.
  #[error(
    "segment {ordinal} ({key}) was sealed by another writer after the same predecessor, so this attempt is \
     superseded"
  )]
  Superseded {
    /// The ordinal both sealed.
    ordinal: u64,
    /// The segment's key.
    key: Key,
    /// The output the other writer published.
    theirs: Key,
  },
  /// The columns labels are joined from are not one entry per row.
  #[error("the labels do not join: {0}")]
  Labels(String),
  /// An artifact this crate wrote does not hold what its kind promises.
  #[error("artifact {key} is not a well-formed {kind}: {reason}")]
  Malformed {
    /// The artifact.
    key: Key,
    /// Its expected kind.
    kind: &'static str,
    /// What is wrong.
    reason: String,
  },
  /// A control request was sent to a run that no process holds.
  #[error(
    "run {} is not live on this machine: no process holds its lock",
    crate::pins::id(run)
  )]
  NotLive {
    /// The run's key.
    run: Key,
  },
  /// No run this machine knows answers to the name given.
  #[error("no run is known as `{id}`: give a run key, a unique prefix of one, a run's name or `PLAN#index`")]
  UnknownRun {
    /// What was asked for.
    id: String,
  },
  /// Several runs answer to the name given.
  #[error("`{id}` names {} runs; give more of the key", matches.len())]
  AmbiguousRun {
    /// What was asked for.
    id: String,
    /// The runs it matches.
    matches: Vec<Key>,
  },
  /// A run whose trainer holds its lock cannot be forgotten or pruned.
  #[error("run {} is live on this machine; stop it before forgetting it", crate::pins::id(run))]
  LiveRun {
    /// The run's key.
    run: Key,
  },
  /// Nothing this store holds says under which numerics epoch a run was keyed.
  #[error(
    "run {} names no numerics epoch: no record, no segment and no `open.json` in this store say which",
    crate::pins::id(run)
  )]
  NoEpoch {
    /// The run's key.
    run: Key,
  },
  /// An export could not be written to its output.
  #[error("cannot write the export")]
  Export(#[source] std::io::Error),
  /// A control request was not acknowledged in time.
  #[error(
    "the trainer of run {} did not acknowledge the {request:?} request (id {id}) within {waited_ms} ms; check that it \
     is still running",
    crate::pins::id(run)
  )]
  NotAcknowledged {
    /// The run's key.
    run: Key,
    /// What was asked.
    request: Request,
    /// The request's id; 0 when it was never sent, because another client's request was still waiting for its
    /// answer.
    id: u64,
    /// How long the client waited.
    waited_ms: u128,
  },
}

/// A closure that wraps an I/O error with the path it concerns, for `map_err`.
pub(crate) fn io(path: impl AsRef<Path>) -> impl FnOnce(std::io::Error) -> RunsError {
  let path = path.as_ref().to_path_buf();

  move |source| RunsError::Io { path, source }
}

/// A closure that wraps a JSON error with the path it concerns, for `map_err`.
pub(crate) fn json(path: impl AsRef<Path>) -> impl FnOnce(serde_json::Error) -> RunsError {
  let path = path.as_ref().to_path_buf();

  move |source| RunsError::Json { path, source }
}
