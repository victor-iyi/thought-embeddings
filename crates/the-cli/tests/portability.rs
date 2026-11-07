//! `the` opens the same store wherever it is run from.

use std::path::Path;
use std::process::Command;

use the::store::{STORE_ENV, WORKSPACE_MARKER};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn store_root(cwd: &Path) -> Result<String, Box<dyn std::error::Error>> {
  let output = Command::new(env!("CARGO_BIN_EXE_the"))
    .args(["--json", "store", "status"])
    .current_dir(cwd)
    .env_remove(STORE_ENV)
    .env_remove("THE_STORE_REMOTE")
    .output()?;
  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
  let status: serde_json::Value = serde_json::from_slice(&output.stdout)?;

  Ok(status["root"].as_str().ok_or("status has a root")?.to_owned())
}

// Assumes the system temporary directory is not inside a thought-embeddings checkout.
#[test]
fn every_subdirectory_of_a_checkout_shares_one_store() -> TestResult {
  let checkout = tempfile::tempdir()?;
  let checkout = checkout.path().canonicalize()?;
  let marker = checkout.join(WORKSPACE_MARKER);
  std::fs::create_dir_all(marker.parent().ok_or("marker has a parent")?)?;
  std::fs::write(&marker, "")?;
  let nested = checkout.join("crates").join("the-cli");
  std::fs::create_dir_all(&nested)?;

  let expected = checkout.join("res").join("store");
  assert_eq!(Path::new(&store_root(&checkout)?), expected);
  assert_eq!(Path::new(&store_root(&nested)?), expected);
  assert!(
    !nested.join("res").exists(),
    "no stray store beside the working directory"
  );
  Ok(())
}

#[test]
fn a_relative_the_store_is_refused() -> TestResult {
  let cwd = tempfile::tempdir()?;
  let output = Command::new(env!("CARGO_BIN_EXE_the"))
    .args(["store", "status"])
    .current_dir(cwd.path())
    .env(STORE_ENV, "relative/store")
    .output()?;

  assert!(!output.status.success());
  assert!(String::from_utf8_lossy(&output.stderr).contains("absolute"));
  assert!(
    !cwd.path().join("relative").exists(),
    "nothing is created for a refused root"
  );
  Ok(())
}

#[test]
fn help_lists_the_global_logging_flags() -> TestResult {
  let output = Command::new(env!("CARGO_BIN_EXE_the")).arg("--help").output()?;
  let help = String::from_utf8(output.stdout)?;

  assert!(output.status.success());
  for flag in [
    "--verbose",
    "--quiet",
    "--color",
    "--log-json",
    "--trace-chrome",
    "--store",
    "--json",
  ] {
    assert!(help.contains(flag), "--help lists {flag}");
  }
  Ok(())
}

#[test]
fn log_json_writes_events_where_it_is_told_from_any_directory() -> TestResult {
  let dir = tempfile::tempdir()?;
  let cwd = dir.path().join("elsewhere");
  std::fs::create_dir_all(&cwd)?;
  let log = dir.path().join("logs").join("run.jsonl");
  let output = Command::new(env!("CARGO_BIN_EXE_the"))
    // No `-v`: the file records the workspace's debug events whatever the console's level.
    .args(["--color", "never", "--json", "--store"])
    .arg(dir.path().join("store"))
    .arg("--log-json")
    .arg(&log)
    .args(["bench", "--mib", "1", "--artifact-mib", "1"])
    .current_dir(&cwd)
    .env_remove("THE_LOG")
    .output()?;

  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
  let events = std::fs::read_to_string(&log)?;
  let saved = events
    .lines()
    .map(serde_json::from_str::<serde_json::Value>)
    .collect::<Result<Vec<_>, _>>()?
    .into_iter()
    .find(|event| event["message"] == "bench report saved")
    .ok_or("the debug event reached the log")?;
  assert_eq!(saved["level"], "DEBUG");
  assert!(
    !String::from_utf8_lossy(&output.stderr).contains("bench report saved"),
    "the console stays at its own level"
  );
  assert!(
    std::fs::read_dir(&cwd)?.next().is_none(),
    "nothing written beside the working directory"
  );
  Ok(())
}

#[test]
fn a_relative_or_missing_remote_is_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  for remote in [
    std::path::PathBuf::from("relative/remote"),
    dir.path().join("not-mounted"),
  ] {
    let output = Command::new(env!("CARGO_BIN_EXE_the"))
      .args(["--color", "never", "--store"])
      .arg(dir.path().join("store"))
      .arg("--remote")
      .arg(&remote)
      .args(["store", "status"])
      .current_dir(dir.path())
      .env_remove("THE_STORE_REMOTE")
      .output()?;
    assert!(!output.status.success(), "{remote:?} was accepted");
  }
  assert!(!dir.path().join("relative").exists() && !dir.path().join("not-mounted").exists());
  Ok(())
}
