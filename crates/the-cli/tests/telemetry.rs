//! The global logging flags end to end: the Chrome trace, `THE_LOG`, and files that cannot be opened.

mod common;

use std::ffi::OsStr;

use common::{SMALL_BENCH, TestResult, text, the, the_with};

#[test]
fn trace_chrome_writes_a_complete_trace_with_the_command_span() -> TestResult {
  let dir = tempfile::tempdir()?;
  let trace = dir.path().join("trace.json");
  let trace_arg = trace.to_str().ok_or("utf-8")?;

  let output = the(
    &dir.path().join("store"),
    &[&["--trace-chrome", trace_arg], &SMALL_BENCH[..]].concat(),
  )?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  // Dropping the guard closes the array, so a complete trace parses as JSON.
  let events: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&trace)?)?;

  assert!(
    events.iter().any(|event| event["name"] == "bench"),
    "the command's span is traced"
  );

  Ok(())
}

#[test]
fn a_trace_and_a_log_are_written_into_folders_that_did_not_exist() -> TestResult {
  let dir = tempfile::tempdir()?;
  let trace = dir.path().join("traces").join("deep").join("trace.json");
  let log = dir.path().join("logs").join("run.jsonl");

  let output = the(
    &dir.path().join("store"),
    &[
      "--trace-chrome",
      trace.to_str().ok_or("utf-8")?,
      "--log-json",
      log.to_str().ok_or("utf-8")?,
      "store",
      "status",
    ],
  )?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  // A complete trace is one JSON array, even when the command opened no span.
  serde_json::from_slice::<Vec<serde_json::Value>>(&std::fs::read(&trace)?)?;
  assert!(log.is_file(), "the log was written where it was asked for too");

  Ok(())
}

#[test]
fn an_invalid_the_log_is_refused_naming_the_variable() -> TestResult {
  let dir = tempfile::tempdir()?;

  let output = the_with(
    &dir.path().join("store"),
    &["store", "status"],
    &[("THE_LOG", OsStr::new("the_store=[[["))],
  )?;

  assert!(!output.status.success());

  assert!(
    text(&output.stderr).contains("THE_LOG is not a valid filter"),
    "{}",
    text(&output.stderr)
  );

  Ok(())
}

#[test]
fn the_log_overrides_quiet_for_the_console() -> TestResult {
  let dir = tempfile::tempdir()?;

  // `-q` alone hides the bench's debug event; `THE_LOG` asks for it by target.
  let quiet = the(&dir.path().join("a"), &SMALL_BENCH)?;

  assert!(!text(&quiet.stderr).contains("bench report saved"));

  let output = the_with(
    &dir.path().join("b"),
    &SMALL_BENCH,
    &[("THE_LOG", OsStr::new("the=debug"))],
  )?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  assert!(
    text(&output.stderr).contains("bench report saved"),
    "{}",
    text(&output.stderr)
  );

  Ok(())
}

#[test]
fn a_log_file_that_cannot_be_opened_fails_the_run_before_any_work() -> TestResult {
  let dir = tempfile::tempdir()?;
  let blocker = dir.path().join("a-file");
  std::fs::write(&blocker, "")?;

  let store = dir.path().join("store");

  for flag in ["--log-json", "--trace-chrome"] {
    let path = blocker.join("run.log");
    let output = the(&store, &[flag, path.to_str().ok_or("utf-8")?, "store", "status"])?;

    assert!(!output.status.success(), "{flag}");

    assert!(
      text(&output.stderr).contains(&format!("cannot open the log file {}", path.display())),
      "{flag}: {}",
      text(&output.stderr)
    );
  }

  assert!(!store.exists(), "telemetry fails before the store is opened");

  Ok(())
}
