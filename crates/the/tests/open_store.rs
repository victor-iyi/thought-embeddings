//! `the::open_store` opens the store the `the` binary would: the shell's `THE_STORE`, else the `.env`'s, else the
//! workspace's `res/store`. The `.env` is read once per process, however often it is loaded.
//!
//! Each test runs its body in a child process (`common`), in the folder and with the environment it needs, so no test
//! sets a variable or a working directory another can see.

mod common;

use std::path::Path;
use std::process::Command;

use the::dotenv::{DOTENV_FILE, NO_DOTENV_ENV};
use the::store::STORE_ENV;
use the::testing::scratch_workspace;

use crate::common::{TestResult, child, is_child, passes};

/// Where the parent tells its child which root it must find.
const EXPECTED: &str = "THE_OPEN_STORE_TEST_EXPECTED";

/// The calling test's child, started in `cwd` without `THE_STORE`, with the workspace's `.env` on or off.
///
/// # Errors
///
/// An I/O error if the path of this test binary cannot be found.
fn child_in(name: &str, cwd: &Path, dotenv: bool) -> std::io::Result<Command> {
  let mut command = child(name)?;
  command.current_dir(cwd).env_remove(STORE_ENV);

  if dotenv {
    command.env_remove(NO_DOTENV_ENV);
  } else {
    command.env(NO_DOTENV_ENV, "1");
  }

  Ok(command)
}

/// Runs the calling test in a child started in `cwd`, where `the::open_store` must open the store at `expected`.
///
/// The child starts as [`child_in`] says, then with `env` set.
fn opens(name: &str, cwd: &Path, dotenv: bool, env: &[(&str, &Path)], expected: &Path) -> TestResult {
  if is_child() {
    let store = the::open_store()?;
    let expected = std::env::var_os(EXPECTED).ok_or("the parent names the root")?;

    assert_eq!(store.root(), Path::new(&expected));
    assert!(store.root().is_dir(), "the store is created when missing");

    return Ok(());
  }

  let mut command = child_in(name, cwd, dotenv)?;
  command.envs(env.iter().copied()).env(EXPECTED, expected);

  passes(command, name)
}

/// A `.env` line that names `store` as the workspace's store.
fn store_line(store: &Path) -> String {
  format!("{STORE_ENV}=\"{}\"\n", store.display())
}

#[test]
fn the_store_named_in_the_workspace_env_file_is_the_one_opened() -> TestResult {
  let (_dir, workspace) = scratch_workspace()?;
  let nested = workspace.join("crates").join("the");
  std::fs::create_dir_all(&nested)?;

  let from_file = workspace.join("elsewhere").join("store");
  std::fs::write(workspace.join(DOTENV_FILE), store_line(&from_file))?;

  opens(
    "the_store_named_in_the_workspace_env_file_is_the_one_opened",
    &nested,
    true,
    &[],
    &from_file,
  )
}

#[test]
fn the_shells_store_wins_over_the_env_file() -> TestResult {
  let (_dir, workspace) = scratch_workspace()?;
  let from_shell = workspace.join("shell").join("store");

  std::fs::write(
    workspace.join(DOTENV_FILE),
    store_line(&workspace.join("file").join("store")),
  )?;

  opens(
    "the_shells_store_wins_over_the_env_file",
    &workspace,
    true,
    &[(STORE_ENV, &from_shell)],
    &from_shell,
  )
}

#[test]
fn a_second_load_gives_the_first_ones_answer_without_reading_the_file_again() -> TestResult {
  /// This test's name, which its child selects.
  const NAME: &str = "a_second_load_gives_the_first_ones_answer_without_reading_the_file_again";

  if is_child() {
    let file = the::dotenv::load()?.ok_or("the workspace has a .env")?;
    let store = the::open_store()?;

    // Read again, this line would be an error.
    std::fs::write(&file, "not a pair\n")?;

    assert_eq!(the::dotenv::load()?, Some(file));
    assert_eq!(the::open_store()?.root(), store.root());

    return Ok(());
  }

  let (_dir, workspace) = scratch_workspace()?;

  std::fs::write(
    workspace.join(DOTENV_FILE),
    store_line(&workspace.join("named").join("store")),
  )?;

  passes(child_in(NAME, &workspace, true)?, NAME)
}

#[test]
fn without_either_the_workspaces_res_store_is_opened() -> TestResult {
  let (_dir, workspace) = scratch_workspace()?;

  // A `.env` that is switched off must not count.
  std::fs::write(workspace.join(DOTENV_FILE), store_line(&workspace.join("ignored")))?;

  opens(
    "without_either_the_workspaces_res_store_is_opened",
    &workspace,
    false,
    &[],
    &workspace.join("res").join("store"),
  )
}
