//! The journeys run, and the connections of the first one are the ones the code makes.

use super::*;
use crate::suites::probe::counted;
use crate::testing::TestResult;

#[test]
fn every_journey_row_runs_once_in_quick_mode() -> TestResult {
  let root = tempfile::tempdir_in(the::store::scratch_root()?)?;
  let home = crate::run::Home::in_store(the::store::Store::open(root.path())?);
  let run = crate::run_in(&home, "journey", journey, &crate::Options::quick())?;

  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();

  assert_eq!(
    names,
    [
      "journey/obtain-2ds-3models",
      "journey/obtain-2ds-3models/old-path",
      "journey/follow-10k",
      "journey/dash-5-tabs",
      "journey/dash-5-tabs/old-path",
      "journey/matrix-4-flex",
      "journey/matrix-4-flex/old-path"
    ]
  );

  Ok(())
}

#[test]
fn obtaining_costs_the_connections_the_code_makes() -> TestResult {
  // Each of the 2 datasets has 4 files and each of the 3 models has 4, and every file is one request on a connection of
  // its own: 20 connections, and nothing else is asked of any host.
  let files = obtain::DATASETS * obtain::FILES + obtain::MODELS * 4;

  assert_eq!(counted(journey, "journey/obtain-2ds-3models")?.count, files as u64);
  assert_eq!(
    counted(journey, "journey/obtain-2ds-3models/old-path")?.count,
    files as u64
  );

  Ok(())
}
