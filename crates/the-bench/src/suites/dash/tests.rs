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
      "dash/slow-client",
      "dash/jobs/log-path",
      "dash/ops/options",
      "dash/ops/command",
      "dash/signals/wave",
      "dash/signals/spectrogram",
      "dash/space/points",
      "dash/space/neighbours",
      "dash/space/compare",
      "dash/store/peek",
      "dash/store/page"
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

#[test]
fn the_open_streams_carry_a_job_s_offsets_not_its_output() -> TestResult {
  let row = measured(dash, "dash/jobs/log-path")?;
  let streamed = row.ops.map_or(0, |ops| ops.count);

  // The quick job prints 256 KiB; eight streams that each carried it would receive 2 MiB.
  assert!(streamed > 0, "each stream hears of the job");
  assert!(streamed < (256 << 10) / 4, "{streamed} bytes for eight streams");

  Ok(())
}
