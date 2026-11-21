//! `the ingest fetch`: prints what a download did, as `fetch` and `build --fetch` both report it.

use std::path::Path;

use serde::Serialize;
use the::ingest::{FetchSummary, Fetched};

use crate::output::{emit, human_bytes};

/// What a fetch did, as `--json` prints it: on its own for `fetch`, under `"fetch"` for `build --fetch`.
#[derive(Debug, Serialize)]
pub(crate) struct FetchReport<'a> {
  /// The source folder the files were placed under.
  root: &'a Path,
  /// Bytes of the files this run completed: a resumed file counts whole, the part it already had included.
  downloaded: u64,
  /// Bytes this run received from the hosts: less than `downloaded` when a file was resumed, more when a host sent
  /// one again from its start.
  transferred: u64,
  /// Wall time of the whole fetch, in seconds.
  seconds: f64,
  /// Every published file the adapter reads, sorted by path.
  files: Vec<FileReport<'a>>,
  /// Partial downloads no fetched file will complete, relative to the source folder; reported, never removed.
  leftovers: &'a [String],
}

/// One file of a [`FetchReport`].
#[derive(Debug, Serialize)]
struct FileReport<'a> {
  /// Its path relative to the source folder.
  path: &'a str,
  /// Its size on disk now, in bytes.
  bytes: u64,
  /// How it was obtained: `present`, `downloaded` or `resumed`.
  outcome: Fetched,
}

impl<'a> FetchReport<'a> {
  /// The report of `summary`, borrowing its paths.
  pub(crate) fn new(summary: &'a FetchSummary) -> Self {
    Self {
      root: &summary.root,
      downloaded: summary.downloaded,
      transferred: summary.transferred,
      seconds: summary.elapsed.as_secs_f64(),
      files: summary
        .files
        .iter()
        .map(|file| FileReport {
          path: &file.path,
          bytes: file.bytes,
          outcome: file.outcome,
        })
        .collect(),
      leftovers: &summary.leftovers,
    }
  }
}

/// Prints what a fetch did: per outcome, how many files; the bytes added to the folder and the bytes received; and
/// any partial download left behind.
///
/// With `json`, a [`FetchReport`] is printed instead: the root, bytes, seconds, every file with its outcome, and the
/// leftovers.
///
/// # Errors
///
/// The JSON report's serialisation or write failure.
pub(crate) fn print_fetch(summary: &FetchSummary, json: bool) -> serde_json::Result<()> {
  if json {
    return emit(&FetchReport::new(summary));
  }

  for line in lines(summary) {
    println!("{line}");
  }

  Ok(())
}

/// The text `the ingest fetch` prints for `summary`: one line of counts and bytes, then one for the leftovers, if
/// there are any.
fn lines(summary: &FetchSummary) -> Vec<String> {
  let count = |outcome: Fetched| summary.files.iter().filter(|f| f.outcome == outcome).count();

  let mut lines = vec![format!(
    "{} files in {}: {} downloaded, {} resumed, {} already present; {} added, {} received in {:.1} s",
    summary.files.len(),
    summary.root.display(),
    count(Fetched::Downloaded),
    count(Fetched::Resumed),
    count(Fetched::Present),
    human_bytes(summary.downloaded),
    human_bytes(summary.transferred),
    summary.elapsed.as_secs_f64()
  )];

  if !summary.leftovers.is_empty() {
    lines.push(format!(
      "{} partial downloads that no fetched file will complete were left in place: {}",
      summary.leftovers.len(),
      summary.leftovers.join(", ")
    ));
  }

  lines
}

#[cfg(test)]
mod tests {
  use std::path::PathBuf;
  use std::time::Duration;

  use the::ingest::FetchedFile;

  use super::*;

  /// A fetch of three files, one per outcome: 6 bytes added, 4 of them received, one partial download left behind.
  fn summary() -> FetchSummary {
    FetchSummary {
      root: PathBuf::from("/data/demo"),
      files: [Fetched::Present, Fetched::Downloaded, Fetched::Resumed]
        .into_iter()
        .zip(["a.mat", "b.mat", "c.mat"])
        .map(|(outcome, path)| FetchedFile {
          path: path.to_owned(),
          bytes: 3,
          outcome,
        })
        .collect(),
      downloaded: 6,
      transferred: 4,
      leftovers: vec!["old.mat.part".to_owned()],
      elapsed: Duration::from_millis(1500),
    }
  }

  #[test]
  fn a_fetch_report_names_every_file_and_spells_outcomes_in_lower_case() -> serde_json::Result<()> {
    let report = serde_json::to_value(FetchReport::new(&summary()))?;

    assert_eq!(
      report,
      serde_json::json!({
        "root": "/data/demo",
        "downloaded": 6,
        "transferred": 4,
        "seconds": 1.5,
        "files": [
          { "path": "a.mat", "bytes": 3, "outcome": "present" },
          { "path": "b.mat", "bytes": 3, "outcome": "downloaded" },
          { "path": "c.mat", "bytes": 3, "outcome": "resumed" },
        ],
        "leftovers": ["old.mat.part"],
      })
    );

    Ok(())
  }

  #[test]
  fn the_text_tells_bytes_added_from_bytes_received_and_names_what_was_left_behind() {
    let mut summary = summary();

    assert_eq!(
      lines(&summary),
      [
        "3 files in /data/demo: 1 downloaded, 1 resumed, 1 already present; 6 B added, 4 B received in 1.5 s",
        "1 partial downloads that no fetched file will complete were left in place: old.mat.part",
      ]
    );

    summary.leftovers.clear();
    assert_eq!(lines(&summary).len(), 1, "no leftovers, no second line");
  }
}
