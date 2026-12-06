//! `testguard closures` end to end, on a workspace of one path package.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use crate::fixture::{scratch, text};

/// A workspace of one path package, `view`, with its lock written offline: nothing to download.
fn closures_workspace(dir: &Path) -> PathBuf {
  let root = dir.join("workspace");
  let view = root.join("crates/view");

  std::fs::create_dir_all(view.join("src")).expect("the member folder");

  std::fs::write(
    root.join("Cargo.toml"),
    "[workspace]\nresolver = \"3\"\nmembers = [\"crates/*\"]\n",
  )
  .expect("a manifest");

  std::fs::write(
    view.join("Cargo.toml"),
    "[package]\nname = \"view\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
  )
  .expect("a member manifest");

  std::fs::write(view.join("src/lib.rs"), "").expect("a library");

  let status = Command::new(env!("CARGO"))
    .args(["generate-lockfile", "--offline", "--quiet"])
    .current_dir(&root)
    .status()
    .expect("cargo runs");

  assert!(status.success());

  root
}

/// Runs `testguard closures` on the workspace at `root` with `extra` options, through the cargo of this build.
fn closures(root: &Path, extra: &[&str]) -> Output {
  Command::new(env!("CARGO_BIN_EXE_testguard"))
    .args(["closures", "--root", text(root)])
    .args(extra)
    .env("CARGO", env!("CARGO"))
    .output()
    .expect("testguard runs")
}

#[test]
fn closures_verify_passes_right_after_closures_wrote_the_file() {
  let dir = scratch("closures-verify");
  let root = closures_workspace(&dir);

  let written = closures(&root, &[]);
  assert!(written.status.success(), "{}", String::from_utf8_lossy(&written.stderr));

  let file = root.join("closures.lock");
  let text = std::fs::read_to_string(&file).expect("the file was written");
  assert!(text.contains("[closure.view]\npackages = 1\n"), "{text}");

  let verified = closures(&root, &["--verify"]);
  assert!(
    verified.status.success(),
    "{}",
    String::from_utf8_lossy(&verified.stderr)
  );

  // A closure edited by hand under fingerprints that still match: the check cannot see it, and `--verify` does.
  std::fs::write(&file, text.replace("  \"view\",", "  \"other\",")).expect("the file is edited");

  assert!(closures(&root, &["--check"]).status.success());

  let caught = closures(&root, &["--verify"]);
  let stderr = String::from_utf8_lossy(&caught.stderr);

  assert_eq!(caught.status.code(), Some(1), "{stderr}");
  assert!(
    stderr.contains("view: ") && stderr.contains("+view, -other"),
    "a diff by package: {stderr}"
  );
}

#[test]
fn the_check_runs_with_an_empty_cargo_home() {
  let dir = scratch("closures-check");
  let root = closures_workspace(&dir);

  assert!(closures(&root, &[]).status.success(), "the file is written with cargo");

  // No cargo anywhere: an empty cargo home, and a path that holds nothing at all.
  let (home, path) = (dir.join("cargo-home"), dir.join("empty-path"));

  for folder in [&home, &path] {
    std::fs::create_dir_all(folder).expect("an empty folder");
  }

  let check = || {
    Command::new(env!("CARGO_BIN_EXE_testguard"))
      .args(["closures", "--check", "--root", text(&root)])
      .env("CARGO_HOME", &home)
      .env("PATH", &path)
      .env_remove("CARGO")
      .output()
      .expect("testguard runs")
  };

  let fresh = check();
  assert!(fresh.status.success(), "{}", String::from_utf8_lossy(&fresh.stderr));

  // A manifest edit the lock does not see.
  let manifest = root.join("crates/view/Cargo.toml");
  let before = std::fs::read_to_string(&manifest).expect("the manifest");
  std::fs::write(&manifest, format!("{before}\n[features]\nfast = []\n")).expect("the manifest is edited");

  let stale = check();
  let stderr = String::from_utf8_lossy(&stale.stderr);

  assert_eq!(stale.status.code(), Some(1), "{stderr}");
  assert!(stderr.contains("closures.lock is stale"), "{stderr}");
  assert!(stderr.contains("cargo run -p the-testguard -- closures"), "{stderr}");

  assert!(
    std::fs::read_dir(&home).expect("the cargo home").next().is_none(),
    "nothing was written to the cargo home"
  );
}
