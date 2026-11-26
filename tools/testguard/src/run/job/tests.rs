//! Tests of supervising a child: the kill timeout, the process group, the bound on output.

use super::*;

/// A `sh -c` command.
fn shell(script: &str) -> Command {
  let mut command = Command::new("/bin/sh");

  command.arg("-c").arg(script);

  command
}

#[test]
fn a_child_that_finishes_reports_its_status_and_output() -> std::io::Result<()> {
  let done = supervise(&mut shell("echo out; echo err >&2; exit 3"), Duration::from_secs(30))?;

  assert_eq!(done.status.and_then(|status| status.code()), Some(3));
  assert_eq!(done.stdout.trim(), "out");
  assert_eq!(done.stderr.trim(), "err");

  Ok(())
}

#[test]
fn a_child_past_its_limit_is_killed_with_everything_it_started() -> std::io::Result<()> {
  // The inner sleep is a grandchild: a plain kill of the shell would leave it holding the pipes open for a minute.
  let done = supervise(
    &mut shell("echo started; sleep 60 & sleep 60"),
    Duration::from_millis(300),
  )?;

  assert!(done.status.is_none(), "it was killed, not finished");
  assert!(done.wall_secs < 20.0, "the group died at once: {} s", done.wall_secs);
  assert_eq!(done.stdout.trim(), "started", "what it printed before the kill is kept");

  Ok(())
}

#[test]
fn output_is_bounded_to_its_end() -> std::io::Result<()> {
  let done = supervise(
    &mut shell("head -c 5000000 /dev/zero | tr '\\0' a; echo; echo the-end"),
    Duration::from_secs(60),
  )?;

  assert!(
    done.stdout.len() <= OUTPUT_TAIL_BYTES,
    "{} bytes kept",
    done.stdout.len()
  );
  assert!(done.stdout.trim_end().ends_with("the-end"), "the end is what is kept");

  Ok(())
}

#[test]
fn a_program_that_cannot_start_is_an_error() {
  assert!(supervise(&mut Command::new("/no/such/program"), Duration::from_secs(1)).is_err());
}

#[test]
fn the_kill_limit_is_three_times_the_budget_and_never_under_two_minutes() {
  assert_eq!(kill_limit(10), Duration::from_secs(120));
  assert_eq!(kill_limit(40), Duration::from_secs(120));
  assert_eq!(kill_limit(100), Duration::from_secs(300));
  assert_eq!(kill_limit(u64::MAX), Duration::from_secs(u64::MAX));
}

#[test]
fn the_toolchain_library_folder_goes_ahead_of_the_search_path_already_set() {
  let current = std::env::join_paths(["/a", "/b"]).ok();
  let path = dylib_path(Path::new("/sysroot/lib"), current.as_deref());
  let folders: Vec<PathBuf> = path.iter().flat_map(std::env::split_paths).collect();

  assert_eq!(folders, ["/sysroot/lib", "/a", "/b"].map(PathBuf::from));
  assert_eq!(
    dylib_path(Path::new("/sysroot/lib"), None),
    Some(OsString::from("/sysroot/lib"))
  );
}

#[test]
fn the_toolchain_names_its_library_folder() {
  assert!(target_libdir().is_some_and(Path::is_dir));
}
