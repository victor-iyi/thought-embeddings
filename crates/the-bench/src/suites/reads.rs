//! The store's read log as a benchmark counter: how many files a call read, exactly.

use std::path::{Path, PathBuf};

use the::store::testing::reads;

use crate::error::BenchError;

/// The reads under one folder, as a counter a row hands to the harness.
#[derive(Clone, Debug)]
pub(crate) struct Reads {
  /// The folder every counted read lies under.
  dir: PathBuf,
}

impl Reads {
  /// Starts recording read events for the rest of the process and counts those under `dir`.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if another global subscriber was installed first and the log cannot record.
  pub(crate) fn under(dir: &Path) -> Result<Self, BenchError> {
    reads::record().map_err(BenchError::other)?;

    Ok(Self { dir: dir.to_owned() })
  }

  /// The counter for `Bencher::ops`: how many reads under the folder were logged so far.
  pub(crate) fn counter(&self) -> impl Fn() -> u64 + 'static {
    let dir = self.dir.clone();

    move || reads::under(&dir).len() as u64
  }

  /// Fails if the log is full, since a full log stops counting and every later count would read as zero.
  ///
  /// # Errors
  ///
  /// [`BenchError::Check`] when the log holds as many reads as it keeps.
  pub(crate) fn room() -> Result<(), BenchError> {
    crate::error::check(!reads::is_full(), "the read log has room for more reads")
  }
}
