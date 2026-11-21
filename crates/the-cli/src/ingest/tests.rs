//! Unit tests of the dispatch and of the build's JSON report.
//!
//! A cancelled action settles as an interrupt, and any other result passes through. A build's report holds the fetch
//! that ran before it.

use std::process::ExitCode;
use std::time::Duration;

use color_eyre::eyre::Report;
use the::data;
use the::ingest::{FetchSummary, Fetched, FetchedFile, IngestError, Options};
use the::store::{Cancel, Outcome, Store, StoreError};

use super::build::{BuildReport, raced_line};
use super::fixture::results_file;
use super::{Action, INTERRUPTED, run, settle};
use crate::tests::TestResult;

/// A cancelled token, as the first interrupt leaves it.
fn cancelled() -> Cancel {
  let cancel = Cancel::new();
  cancel.cancel();

  cancel
}

#[test]
fn a_cancelled_fetch_or_build_returns_interrupted_without_touching_the_network_or_a_unit() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;

  // Never read: the build stops before its first unit starts, so the bytes need not be a MAT file.
  std::fs::write(work.path().join("resultsZAA_NR.mat"), "never parsed")?;

  let source = Some(work.path().to_path_buf());

  let actions = [
    Action::Fetch {
      dataset: "zuco1".to_owned(),
      source: source.clone(),
      downloads: Some(1),
      refresh: false,
    },
    Action::Build {
      dataset: "zuco1".to_owned(),
      source,
      fetch: false,
      jobs: Some(1),
      downloads: None,
      refresh: false,
    },
  ];

  for action in &actions {
    let code = run(|| Ok(store.clone()), action, true, &cancelled())?;
    assert_eq!(code, ExitCode::from(INTERRUPTED), "{action:?}");
  }

  assert_eq!(store.status()?.artifacts, 0, "nothing was built");

  Ok(())
}

#[test]
fn a_cancellation_from_either_layer_settles_as_interrupted() -> TestResult {
  let cancellations = [
    Report::from(IngestError::Cancelled),
    Report::from(IngestError::Store(StoreError::Cancelled)),
    Report::from(StoreError::Cancelled),
  ];

  for cancelled in cancellations {
    assert_eq!(settle(Err(cancelled), "interrupted")?, ExitCode::from(INTERRUPTED));
  }

  Ok(())
}

#[test]
fn any_other_result_passes_through_settle_unchanged() -> TestResult {
  assert_eq!(settle(Ok(ExitCode::FAILURE), "unused")?, ExitCode::FAILURE);

  let error = settle(Err(IngestError::NoRemote("zuco9".to_owned()).into()), "unused")
    .err()
    .ok_or("an error")?;

  assert!(error.to_string().contains("zuco9"), "{error}");

  Ok(())
}

#[test]
fn a_build_report_holds_the_fetch_that_ran_before_it_and_null_without_one() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let source = work.path().join("source");

  std::fs::create_dir(&source)?;
  std::fs::write(source.join("resultsZAA_NR.mat"), results_file("One."))?;

  let summary = the::ingest::build(&store, data::adapter("zuco1")?, &source, &Options::default())?;

  let fetched = FetchSummary {
    root: source.clone(),
    files: vec![FetchedFile {
      path: "resultsZAA_NR.mat".to_owned(),
      bytes: 7,
      outcome: Fetched::Downloaded,
    }],
    downloaded: 7,
    transferred: 7,
    leftovers: Vec::new(),
    elapsed: Duration::from_secs(2),
  };

  let unmet = ["neural.sentence".to_owned()];
  let with_fetch = serde_json::to_value(BuildReport::new(&summary, Some(&fetched), &unmet))?;

  assert_eq!(with_fetch["fetch"]["downloaded"], 7);
  assert_eq!(with_fetch["fetch"]["files"][0]["outcome"], "downloaded");
  assert_eq!(with_fetch["dataset"], "zuco1");
  assert_eq!(with_fetch["key"], summary.key.to_hex());
  assert_eq!(with_fetch["source"], summary.source_key.to_hex());
  assert_eq!((&with_fetch["parsed"], &with_fetch["lowered"]), (&1.into(), &1.into()));
  assert_eq!(with_fetch["nothing_done"], false);
  assert_eq!(with_fetch["units"][0]["name"], "resultsZAA_NR.mat");
  assert_eq!(with_fetch["units"][0]["lowered"], "created");
  assert_eq!(with_fetch["index"], serde_json::to_value(&summary.index)?);
  assert_eq!(with_fetch["unmet"], serde_json::json!(["neural.sentence"]));

  let without = serde_json::to_value(BuildReport::new(&summary, None, &[]))?;

  assert!(
    without.get("fetch").is_some_and(serde_json::Value::is_null),
    "the key is always there, null without --fetch: {without}"
  );

  Ok(())
}

#[test]
fn a_build_reports_the_work_it_did_twice_and_says_nothing_when_it_raced_with_no_one() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let source = work.path().join("source");

  std::fs::create_dir(&source)?;
  std::fs::write(source.join("resultsZAA_NR.mat"), results_file("One."))?;

  let mut summary = the::ingest::build(&store, data::adapter("zuco1")?, &source, &Options::default())?;

  assert_eq!(serde_json::to_value(BuildReport::new(&summary, None, &[]))?["raced"], 0);
  assert_eq!(raced_line(summary.raced()), None);

  // As if another run had published this unit's recording while this one was lowering it.
  summary.units[0].lowered = Outcome::Raced;

  assert_eq!(serde_json::to_value(BuildReport::new(&summary, None, &[]))?["raced"], 1);

  assert_eq!(
    raced_line(summary.raced()).as_deref(),
    Some("1 parses or lowerings were done twice: another run published the same artifacts first")
  );

  Ok(())
}

#[test]
fn refresh_needs_fetch_on_build() {
  use clap::Parser as _;

  let refused = crate::Cli::try_parse_from(["the", "ingest", "build", "--refresh"]).err();

  assert_eq!(
    refused.map(|error| error.kind()),
    Some(clap::error::ErrorKind::MissingRequiredArgument),
    "a build that does not fetch lists nothing to refresh"
  );

  assert!(crate::Cli::try_parse_from(["the", "ingest", "build", "--fetch", "--refresh"]).is_ok());
  assert!(crate::Cli::try_parse_from(["the", "ingest", "fetch", "--refresh"]).is_ok());
}
