//! Benchmark errors: one enum, [`BenchError`], for everything a run can report.
//!
//! A benchmark that got slower is never an error. An error means a benchmark could not be measured at all: its inputs
//! could not be built, its routine failed, or the command line was wrong.
//!
//! ```
//! use the_bench::{BenchError, check};
//!
//! assert!(check(1 + 1 == 2, "addition works").is_ok());
//! let failed = check(false, "the artifact was created");
//!
//! assert!(matches!(failed, Err(BenchError::Check(claim)) if claim.contains("created")));
//! ```

use std::path::PathBuf;

use the::adapter::IngestError;
use the::adapter::hdf5::Hdf5Error;
use the::adapter::mat::MatError;
use the::adapter::mat73::Mat73Error;
use the::ir::IrError;
use the::store::{BoxError, StoreError};
use the::verdict::VerdictError;
use the::view::ViewError;

use crate::options::USAGE;

// One variant for each error type a suite's routine meets, so a routine propagates it with `?`.
/// Everything that can stop a benchmark run.
///
/// The [`Display`](std::fmt::Display) form of each variant is a complete sentence fit for a user; a wrapper names
/// its own context and leaves the cause to [`std::error::Error::source`].
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, check};
/// use the_store::WithCauses;
///
/// let failed = check(false, "the artifact was created").map_err(|source| BenchError::Benchmark {
///   name: "store/publish".to_owned(),
///   source: Box::new(source),
/// });
/// let Err(error) = failed else { panic!("the check does not hold") };
///
/// assert_eq!(error.to_string(), r#"benchmark "store/publish" failed"#);
/// assert_eq!(
///   WithCauses(&error).to_string(),
///   r#"benchmark "store/publish" failed: a benchmark's own check did not hold: the artifact was created"#
/// );
/// ```
#[derive(Debug, thiserror::Error)]
pub enum BenchError {
  /// The store failed: opening it, publishing into it, or reading a report back.
  #[error(transparent)]
  Store(#[from] StoreError),
  /// THE-IR refused a recording, a dataset index or a text table.
  #[error(transparent)]
  Ir(#[from] IrError),
  /// The MAT v5 reader refused a file.
  #[error(transparent)]
  Mat(#[from] MatError),
  /// The MAT v7.3 reader refused a file.
  #[error(transparent)]
  Mat73(#[from] Mat73Error),
  /// The HDF5 reader refused a file.
  #[error(transparent)]
  Hdf5(#[from] Hdf5Error),
  /// The ingest engine, or an adapter it ran, failed: a parse, a lowering, a digest or an index.
  #[error(transparent)]
  Ingest(#[from] IngestError),
  /// A view could not be built or read: epochs, masks, a NaN scan or a split.
  #[error(transparent)]
  View(#[from] ViewError),
  /// A score, a floor or an interval could not be computed.
  #[error(transparent)]
  Verdict(#[from] VerdictError),
  /// A scratch file or folder could not be made or read, or a child process could not be started.
  #[error("cannot read or write {path}")]
  Io {
    /// The path the operation touched.
    path: PathBuf,
    /// The underlying error.
    source: std::io::Error,
  },
  /// A report could not be written as JSON.
  #[error("cannot write the report as JSON")]
  Json(#[from] serde_json::Error),
  /// The workspace's `.env` file could not be read.
  #[error(transparent)]
  Dotenv(#[from] the::dotenv::DotenvError),
  /// The command line held something the harness does not know.
  #[error("{0}\n\n{USAGE}")]
  Usage(String),
  /// A benchmark's closure, or the routine it measured, failed.
  #[error("benchmark {name:?} failed")]
  Benchmark {
    /// The benchmark.
    name: String,
    /// What went wrong.
    source: BoxError,
  },
  /// Two benchmarks of one suite share a name; reports and comparisons go by name.
  #[error("benchmark {0:?} is defined twice in one suite; give each benchmark a name of its own")]
  Duplicate(String),
  /// A benchmark's closure returned without measuring anything, or measured twice.
  #[error("benchmark {0:?} must call `iter` (or one of its variants) exactly once")]
  NotMeasuredOnce(String),
  /// A check a benchmark makes on its own result did not hold (see [`check`]).
  #[error("a benchmark's own check did not hold: {0}")]
  Check(String),
  /// A benchmark asked for scratch space outside a workspace and without `THE_STORE`.
  #[error(
    "no place for scratch files: run inside a thought-embeddings workspace, or set THE_STORE to an absolute path"
  )]
  NoScratch,
  /// The child process of a process benchmark failed, or did not report.
  #[error("the child process of benchmark {name:?} failed: {reason}")]
  Child {
    /// The benchmark the child ran.
    name: String,
    /// What went wrong.
    reason: String,
  },
  /// Any other failure a suite meets while it builds its inputs.
  #[error(transparent)]
  Other(BoxError),
}

impl BenchError {
  /// Wraps any error a suite meets, for `map_err`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_bench::BenchError;
  ///
  /// let parsed = "x".parse::<u32>().map_err(BenchError::other);
  /// assert!(matches!(parsed, Err(BenchError::Other(_))));
  /// ```
  pub fn other(error: impl Into<BoxError>) -> Self {
    Self::Other(error.into())
  }
}

// A routine's result goes through `black_box` and is dropped, so a benchmark that quietly measures a failure or a
// cache hit would print a fast, wrong number. A suite states what must be true of each result with this.
/// Fails with [`BenchError::Check`] unless `holds`.
///
/// # Errors
///
/// [`BenchError::Check`] naming `claim` when `holds` is false.
pub fn check(holds: bool, claim: &str) -> Result<(), BenchError> {
  if holds {
    Ok(())
  } else {
    Err(BenchError::Check(claim.to_owned()))
  }
}

/// Attaches a path to an I/O error, for `map_err`.
pub(crate) fn io(path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> BenchError {
  let path = path.into();

  move |source| BenchError::Io { path, source }
}
