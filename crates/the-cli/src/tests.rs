//! The command line's own definition: clap's checks, and how the global flags parse around a subcommand.

use clap::CommandFactory as _;

use super::*;

/// What each test returns: its first error fails it.
pub(crate) type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn cli_definition_is_valid() {
  Cli::command().debug_assert();
}

#[test]
fn global_flags_parse_after_the_subcommand() -> Result<(), clap::Error> {
  let cli = Cli::try_parse_from([
    "the",
    "store",
    "status",
    "-vv",
    "--color",
    "never",
    "--log-json",
    "run.jsonl",
    "--trace-chrome",
    "trace.json",
  ])?;

  assert_eq!(cli.verbose, 2);
  assert_eq!(cli.color, the::telemetry::Color::Never);
  assert_eq!(cli.log_json, Some(PathBuf::from("run.jsonl")));
  assert_eq!(cli.trace_chrome, Some(PathBuf::from("trace.json")));

  Ok(())
}

#[test]
fn downloads_is_read_by_fetch_and_by_a_build_that_fetches_and_refused_by_one_that_does_not() -> Result<(), clap::Error>
{
  /// The ingest action a command line names.
  fn action(line: &[&str]) -> Result<ingest::Action, clap::Error> {
    match Cli::try_parse_from(line)?.command {
      Command::Ingest { action } => Ok(action),
      other => panic!("an ingest command line parsed as {other:?}"),
    }
  }

  // `--jobs` is the hidden old name of `--downloads` on a fetch.
  for flag in ["--downloads", "--jobs"] {
    assert!(matches!(
      action(&["the", "ingest", "fetch", flag, "2"])?,
      ingest::Action::Fetch { downloads: Some(2), .. }
    ));
  }

  assert!(matches!(
    action(&["the", "ingest", "build", "--fetch", "--jobs", "3", "--downloads", "2"])?,
    ingest::Action::Build {
      fetch: true,
      jobs: Some(3),
      downloads: Some(2),
      ..
    }
  ));

  let alone = action(&["the", "ingest", "build", "--downloads", "2"]).err();

  assert_eq!(
    alone.map(|error| error.kind()),
    Some(clap::error::ErrorKind::MissingRequiredArgument)
  );

  Ok(())
}

#[test]
fn remote_takes_a_folder_or_stands_bare_after_a_subcommand() -> Result<(), clap::Error> {
  let plan = "0".repeat(64);

  let named = Cli::try_parse_from(["the", "--remote", "/mnt/tier", "train", "worker", "--plan", &plan])?;
  assert_eq!(named.remote_flag, Some(Some(PathBuf::from("/mnt/tier"))));

  // The form the matrix starts its workers with: a bare flag at the end.
  let bare = Cli::try_parse_from(["the", "train", "worker", "--plan", &plan, "--remote"])?;
  assert_eq!(bare.remote_flag, Some(None));

  let absent = Cli::try_parse_from(["the", "store", "status"])?;
  assert_eq!(absent.remote_flag, None);

  Ok(())
}

#[test]
fn quiet_and_verbose_are_refused_together() {
  let error = Cli::try_parse_from(["the", "-q", "-v", "store", "status"]).err();

  assert_eq!(error.map(|e| e.kind()), Some(clap::error::ErrorKind::ArgumentConflict));
}

#[test]
fn an_interrupt_ends_any_command_with_130_whether_it_returned_a_status_or_an_error() {
  let taken = Cancel::new();
  taken.cancel();

  let failed = || Err(color_eyre::eyre::eyre!("the library gave up"));

  assert_eq!(settle(failed(), &taken).ok(), Some(ExitCode::from(INTERRUPTED)));
  assert_eq!(
    settle(Ok(ExitCode::SUCCESS), &taken).ok(),
    Some(ExitCode::from(INTERRUPTED))
  );

  // With no interrupt a status and an error pass through unchanged.
  let free = Cancel::new();

  assert_eq!(settle(Ok(ExitCode::from(3)), &free).ok(), Some(ExitCode::from(3)));
  assert!(settle(failed(), &free).is_err());
}

/// Every `.rs` file under `dir`, found by walking it.
fn sources(dir: &std::path::Path, found: &mut Vec<PathBuf>) -> std::io::Result<()> {
  for entry in std::fs::read_dir(dir)? {
    let path = entry?.path();

    if path.is_dir() {
      sources(&path, found)?;
    } else if path.extension().is_some_and(|extension| extension == "rs") {
      found.push(path);
    }
  }

  Ok(())
}

#[test]
fn no_command_sleeps_to_watch_its_cancel() -> TestResult {
  // Built in pieces so this file does not hold the needle it looks for.
  let needle = concat!("thread", "::", "sleep");
  let mut files = Vec::new();

  sources(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files)?;

  let sleeping: Vec<_> = files
    .iter()
    .filter(|file| std::fs::read_to_string(file).is_ok_and(|text| text.contains(needle)))
    .collect();

  assert!(files.len() > 10, "the walk found the sources");
  assert!(
    sleeping.is_empty(),
    "a command sleeps instead of waiting on its cancel: {sleeping:?}"
  );

  Ok(())
}
