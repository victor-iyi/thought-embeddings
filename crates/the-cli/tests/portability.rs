//! `the` opens the same store wherever it is run from, and reads the workspace's `.env` only for what the shell left
//! unset.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{ISOLATED_ENV, TestResult, binary, binary_under};
use the::dotenv::{DOTENV_FILE, NO_DOTENV_ENV};
use the::store::STORE_ENV;
use the::testing::scratch_workspace;

/// The store root `the --json store status` reports, run in `cwd` with `env` set on top of a cleaned environment.
fn store_root(mut command: Command, cwd: &Path, env: &[(&str, &Path)]) -> Result<PathBuf, Box<dyn std::error::Error>> {
  command.args(["--json", "store", "status"]).current_dir(cwd);

  for (var, value) in env {
    command.env(var, value);
  }

  let output = command.output()?;
  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

  let status: serde_json::Value = serde_json::from_slice(&output.stdout)?;

  Ok(PathBuf::from(status["root"].as_str().ok_or("status has a root")?))
}

/// The binary with the workspace's `.env` left on, as a user runs it.
fn with_dotenv() -> Command {
  let mut command = binary();
  command.env_remove(NO_DOTENV_ENV);

  command
}

#[test]
fn every_spawn_starts_without_the_variables_a_developer_may_have_exported() {
  for command in [binary(), binary_under("nohup")] {
    let envs: Vec<_> = command.get_envs().collect();

    for name in ISOLATED_ENV {
      assert!(
        envs.iter().any(|(var, value)| *var == name && value.is_none()),
        "{name} is removed from the child's environment"
      );
    }

    assert!(
      envs.iter().any(|(var, value)| *var == NO_DOTENV_ENV && value.is_some()),
      "the workspace's .env is switched off"
    );
  }
}

#[test]
fn every_subdirectory_of_a_workspace_shares_one_store() -> TestResult {
  let (_dir, workspace) = scratch_workspace()?;
  let nested = workspace.join("crates").join("the-cli");
  std::fs::create_dir_all(&nested)?;

  let expected = workspace.join("res").join("store");
  assert_eq!(store_root(binary(), &workspace, &[])?, expected);
  assert_eq!(store_root(binary(), &nested, &[])?, expected);

  assert!(
    !nested.join("res").exists(),
    "no stray store beside the working directory"
  );

  Ok(())
}

#[test]
fn the_workspace_env_file_fills_an_unset_or_empty_variable_and_a_set_one_wins() -> TestResult {
  let (_dir, workspace) = scratch_workspace()?;
  let nested = workspace.join("crates").join("the-cli");
  std::fs::create_dir_all(&nested)?;

  let from_file = workspace.join("elsewhere").join("store");

  std::fs::write(
    workspace.join(DOTENV_FILE),
    format!("# the store, outside res/\n{STORE_ENV}=\"{}\"\n", from_file.display()),
  )?;

  assert_eq!(
    store_root(with_dotenv(), &nested, &[])?,
    from_file,
    "read from any subdirectory"
  );

  assert_eq!(
    store_root(with_dotenv(), &nested, &[(STORE_ENV, Path::new(""))])?,
    from_file,
    "an empty variable counts as unset"
  );

  let from_shell = workspace.join("shell").join("store");

  assert_eq!(
    store_root(with_dotenv(), &nested, &[(STORE_ENV, &from_shell)])?,
    from_shell,
    "the shell's value wins"
  );

  assert_eq!(
    store_root(binary(), &nested, &[])?,
    workspace.join("res").join("store"),
    "switched off, the default res/store applies"
  );

  Ok(())
}

// The file is read before the command line is parsed, so that nothing reads a `THE_*` variable first. A file that
// cannot be trusted therefore stops every run, whatever it was asked to do.
#[test]
fn a_malformed_env_file_stops_every_run_even_help_and_names_the_file() -> TestResult {
  let (_dir, workspace) = scratch_workspace()?;
  std::fs::write(workspace.join(DOTENV_FILE), "not a pair\n")?;

  for args in [&["--color", "never", "store", "status"][..], &["--help"]] {
    let output = with_dotenv().args(args).current_dir(&workspace).output()?;

    assert!(!output.status.success(), "{args:?} ran past a malformed file");
    assert!(output.stdout.is_empty(), "{args:?} printed nothing but the error");

    assert!(
      String::from_utf8_lossy(&output.stderr).contains(DOTENV_FILE),
      "{args:?}: the error names the file"
    );
  }

  Ok(())
}

/// The remote tier `the --json store status` reports, run in `workspace` with `args` before the subcommand.
fn remote_of(command: &mut Command, workspace: &Path, args: &[&Path]) -> Result<String, Box<dyn std::error::Error>> {
  command.arg("--json").current_dir(workspace);

  for arg in args {
    command.arg(arg);
  }

  let output = command.args(["store", "status"]).output()?;
  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

  let status: serde_json::Value = serde_json::from_slice(&output.stdout)?;

  Ok(status["remote"].as_str().unwrap_or("none").to_owned())
}

#[test]
fn the_env_file_names_the_remote_tier_unless_the_flag_does() -> TestResult {
  let (_dir, workspace) = scratch_workspace()?;
  let from_file = workspace.join("drive");
  let from_flag = workspace.join("flag");
  std::fs::create_dir_all(&from_file)?;
  std::fs::create_dir_all(&from_flag)?;

  std::fs::write(
    workspace.join(DOTENV_FILE),
    format!("THE_STORE_REMOTE=\"{}\"\n", from_file.display()),
  )?;

  let reported = remote_of(&mut with_dotenv(), &workspace, &[])?;
  assert!(reported.ends_with(&*from_file.to_string_lossy()), "{reported}");

  let flag = remote_of(&mut with_dotenv(), &workspace, &[Path::new("--remote"), &from_flag])?;
  assert!(flag.ends_with(&*from_flag.to_string_lossy()), "--remote wins: {flag}");

  assert_eq!(
    remote_of(&mut binary(), &workspace, &[])?,
    "none",
    "switched off, no tier"
  );

  Ok(())
}

#[test]
fn a_relative_the_store_is_refused() -> TestResult {
  let cwd = tempfile::tempdir()?;

  let output = binary()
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
  let output = binary().arg("--help").output()?;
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

  let output = binary()
    // No `-v`: the file records the workspace's debug events whatever the console's level.
    .args(["--color", "never", "--json", "--store"])
    .arg(dir.path().join("store"))
    .arg("--log-json")
    .arg(&log)
    .args(common::SMALL_BENCH)
    .current_dir(&cwd)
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
    let output = binary()
      .args(["--color", "never", "--store"])
      .arg(dir.path().join("store"))
      .arg("--remote")
      .arg(&remote)
      .args(["store", "status"])
      .current_dir(dir.path())
      .output()?;

    assert!(!output.status.success(), "{remote:?} was accepted");
  }

  assert!(!dir.path().join("relative").exists() && !dir.path().join("not-mounted").exists());

  Ok(())
}
