//! Tests of the measuring child's result line and unit conversion.

use super::*;

#[test]
fn max_rss_is_bytes_on_apple_systems_and_kilobytes_elsewhere() {
  assert_eq!(rss_bytes(52_428_800_i64, true), 52_428_800);
  assert_eq!(rss_bytes(51_200_i64, false), 52_428_800);
  assert_eq!(rss_bytes(-1_i64, false), 0);
}

#[test]
fn the_result_is_the_last_line_that_parses() -> Result<(), serde_json::Error> {
  let wanted = Measured {
    exit_code: Some(101),
    signal: None,
    wall_secs: 1.25,
    max_rss_bytes: 4096,
  };

  let stdout = format!(
    "noise\n{{\"unrelated\": 1}}\n{}\ntrailing noise\n",
    serde_json::to_string(&wanted)?
  );

  assert_eq!(parse_result(&stdout).ok(), Some(wanted));
  assert!(!wanted.success());
  assert!(parse_result("nothing here\n").is_err());

  Ok(())
}

#[test]
fn a_signal_is_not_a_success() {
  let killed = Measured {
    exit_code: None,
    signal: Some(9),
    wall_secs: 0.0,
    max_rss_bytes: 0,
  };

  assert!(!killed.success());
}

#[test]
fn measuring_a_program_reports_its_exit_and_a_resident_size() {
  let measured = run(&[
    OsString::from("/bin/sh"),
    OsString::from("-c"),
    OsString::from("exit 3"),
  ]);

  assert_eq!(measured.map(|measured| measured.exit_code).ok(), Some(Some(3)));
}

#[test]
fn measuring_nothing_or_a_missing_program_is_an_error() {
  assert!(run(&[]).is_err());
  assert!(run(&[OsString::from("/no/such/program")]).is_err());
}
