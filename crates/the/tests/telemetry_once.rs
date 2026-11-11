//! Telemetry installs once per process, and its guard flushes the JSON log.
//!
//! Its own test binary, so no other test has installed a global subscriber first.

use the::telemetry::{Options, TelemetryError};

#[test]
fn a_second_init_is_refused_and_the_first_guard_flushes_the_json_log() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let log = dir.path().join("logs").join("run.jsonl");

  let options = Options {
    console: false,
    json_log: Some(log.clone()),
    ..Options::default()
  };

  let guard = the::telemetry::init(options.clone())?;
  tracing::info!(target: "the::test", files = 3, "parsed");

  assert!(matches!(
    the::telemetry::init(options),
    Err(TelemetryError::AlreadyInitialised)
  ));

  drop(guard);

  let line = std::fs::read_to_string(&log)?;
  let event: serde_json::Value = serde_json::from_str(line.lines().next().ok_or("one line")?)?;

  assert_eq!(event["message"], "parsed");
  assert_eq!(event["files"], 3);
  assert_eq!(event["level"], "INFO");

  Ok(())
}
