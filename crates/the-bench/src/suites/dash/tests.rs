//! The dashboard rows run and count what the code does.

use super::*;
use crate::suites::probe::measured;
use crate::testing::TestResult;

#[test]
fn every_dash_row_runs_once_in_quick_mode() -> TestResult {
  let run = crate::run_in(
    &crate::run::Home::in_store(crate::testing::store()?.1),
    "dash",
    dash,
    &crate::Options::quick(),
  )?;

  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();

  assert_eq!(
    names,
    [
      "dash/run-page/cold",
      "dash/now/10-runs",
      "dash/snapshot/8-runs",
      "dash/stream/backfill-5k",
      "dash/cheap/64-idle-sockets",
      "dash/slow-client"
    ]
  );

  Ok(())
}

#[test]
fn a_run_page_reads_no_logged_file_today() -> TestResult {
  let row = measured(dash, "dash/run-page/cold")?;

  assert_eq!(row.ops.map(|ops| ops.count), Some(0));

  Ok(())
}
