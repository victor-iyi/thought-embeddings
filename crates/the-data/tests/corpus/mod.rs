//! What the test binaries that read ZuCo files share: where a real results file lies, and parsing one into L2.

// Not `expect`: which of the two helpers a test binary calls differs from one to the next.
#![allow(dead_code, reason = "each test binary uses a different subset")]
#![expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

use std::path::{Path, PathBuf};

use the_data::zuco::FileReport;
use the_data::zuco1::ZUCO1;

/// The results file `name` of the ZuCo 1.0 source folder, in its `Matlab files` or beside it; `None` if absent.
pub fn corpus_file(name: &str) -> Option<PathBuf> {
  let root = the_ingest::default_source("zuco1").ok()?;

  [root.join("Matlab files").join(name), root.join(name)]
    .into_iter()
    .find(|p| p.is_file())
}

/// Parses the ZuCo 1.0 file `source` into an L2 artifact in `dir`, by path; returns its report.
pub fn parse_to(dir: &Path, source: &Path) -> FileReport {
  ZUCO1.parse_file(source, dir).unwrap()
}
