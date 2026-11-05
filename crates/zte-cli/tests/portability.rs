//! `zte-rs` opens the same store wherever it is run from.

use std::path::Path;
use std::process::Command;

use zte::store::{STORE_ENV, WORKSPACE_MARKER};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn store_root(cwd: &Path) -> Result<String, Box<dyn std::error::Error>> {
  let output = Command::new(env!("CARGO_BIN_EXE_zte-rs"))
    .args(["--json", "store", "status"])
    .current_dir(cwd)
    .env_remove(STORE_ENV)
    .env_remove("ZTE_STORE_REMOTE")
    .output()?;
  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
  let status: serde_json::Value = serde_json::from_slice(&output.stdout)?;

  Ok(status["root"].as_str().ok_or("status has a root")?.to_owned())
}

// Assumes the system temporary directory is not inside a zte-rs checkout.
#[test]
fn every_subdirectory_of_a_checkout_shares_one_store() -> TestResult {
  let checkout = tempfile::tempdir()?;
  let checkout = checkout.path().canonicalize()?;
  let marker = checkout.join(WORKSPACE_MARKER);
  std::fs::create_dir_all(marker.parent().ok_or("marker has a parent")?)?;
  std::fs::write(&marker, "")?;
  let nested = checkout.join("crates").join("zte-cli");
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
fn a_relative_zte_store_is_refused() -> TestResult {
  let cwd = tempfile::tempdir()?;
  let output = Command::new(env!("CARGO_BIN_EXE_zte-rs"))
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
