//! `the verdict`: floors on built datasets (a KaraOne-shaped trial cohort and a reading cohort) through the store's
//! cache, scores of archives against the parity fixtures, and the parity instrument check.
//!
//! One file per action (`floors`, `score`, `parity`); this one holds what they share.

#[path = "../common/mod.rs"]
mod common;

mod floors;
mod parity;
mod score;

use std::path::{Path, PathBuf};
use std::process::Output;

use common::{TestResult, text};
use serde_json::Value;
use the::store::Store;
use the::view::testing::{self, CohortSize};

/// The shape of the reading cohort: five subjects read six sentences of four words in two tasks.
const SIZE: CohortSize = CohortSize {
  subjects: 5,
  sentences: 6,
  words: 4,
  channels: 2,
};

/// The fixtures the-verdict ships its own tests with.
fn fixtures() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../the-verdict/tests/fixtures")
}

/// A scratch folder and the path of a store inside it that holds the dataset `id`: `trials` (KaraOne-shaped: class
/// labels, no words) or `cohort` (sentences with word counts).
fn built(id: &str) -> Result<(tempfile::TempDir, PathBuf), Box<dyn std::error::Error>> {
  let work = tempfile::tempdir()?;
  let path = work.path().join("store");
  let store = Store::open(&path)?;

  match id {
    "trials" => testing::trial_cohort(&store, id)?,
    _ => testing::cohort(&store, id, SIZE)?,
  };

  Ok((work, path))
}

/// Parses stdout as JSON, naming both streams when it is not.
fn json(output: &Output) -> Result<Value, String> {
  serde_json::from_slice(&output.stdout).map_err(|error| {
    format!(
      "{error}: stdout {:?}, stderr {:?}",
      text(&output.stdout),
      text(&output.stderr)
    )
  })
}

/// The metric `name` (`top-K`, `mrr` or `rank_percentile`) of a scorecard document.
fn metric<'a>(card: &'a Value, name: &str) -> Option<&'a Value> {
  card["metrics"].as_array()?.iter().find(|metric| {
    let kind = metric["name"]["metric"].as_str().unwrap_or_default();

    match name.strip_prefix("top-") {
      Some(k) => kind == "top" && metric["name"]["k"].as_u64().map(|n| n.to_string()).as_deref() == Some(k),
      None => kind == name,
    }
  })
}

/// A path as text.
fn utf8(path: &Path) -> Result<&str, &'static str> {
  path.to_str().ok_or("a UTF-8 path")
}

#[test]
fn the_verdict_command_needs_an_action() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = common::the(&dir.path().join("store"), &["verdict"])?;

  assert_eq!(output.status.code(), Some(2));
  assert!(text(&output.stderr).contains("floors"), "{}", text(&output.stderr));

  Ok(())
}
