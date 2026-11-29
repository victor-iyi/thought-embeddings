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

/// Every command under `command`, with its path of names from the root (the root's own path is empty); `help` left
/// out.
fn commands<'a>(command: &'a clap::Command, path: &[String], found: &mut Vec<(Vec<String>, &'a clap::Command)>) {
  found.push((path.to_vec(), command));

  for sub in command.get_subcommands().filter(|sub| sub.get_name() != "help") {
    let mut deeper = path.to_vec();
    deeper.push(sub.get_name().to_owned());

    commands(sub, &deeper, found);
  }
}

/// The names of the subcommands `matches` went through, from the root.
fn matched_path(matches: &clap::ArgMatches) -> Vec<String> {
  let mut path = Vec::new();
  let mut at = matches;

  while let Some((name, deeper)) = at.subcommand() {
    path.push(name.to_owned());
    at = deeper;
  }

  path
}

#[test]
fn every_example_in_the_help_parses_as_the_command_it_shows() {
  let root = Cli::command();
  let mut found = Vec::new();
  commands(&root, &[], &mut found);

  assert!(found.len() > 60, "the walk found the commands: {}", found.len());

  for (path, command) in &found {
    let name = format!("the {}", path.join(" "));
    let help = command.get_after_long_help().map_or_default(ToString::to_string);
    let Some((_, block)) = help.split_once("Examples:") else {
      panic!("`{name}` has no Examples block in its long help");
    };
    let lines: Vec<&str> = block.lines().map(str::trim).filter(|line| !line.is_empty()).collect();

    assert!(!lines.is_empty(), "`{name}` lists no example");

    for line in lines {
      let words: Vec<&str> = line.split(" #").next().unwrap_or(line).split_whitespace().collect();
      let matches = root.clone().try_get_matches_from(&words);

      let matches = match matches {
        Ok(matches) => matches,
        Err(error) => panic!("`{line}` (an example of `{name}`) does not parse:\n{error}"),
      };
      let shown = matched_path(&matches);

      assert!(
        shown.starts_with(path),
        "`{line}` is an example of `{name}` but runs `the {}`",
        shown.join(" ")
      );
    }
  }
}

#[test]
fn every_command_and_argument_says_what_it_is_in_one_voice() {
  let root = Cli::command();
  let mut found = Vec::new();
  commands(&root, &[], &mut found);

  for (path, command) in &found {
    let name = format!("the {}", path.join(" "));
    let about = command.get_about().map_or_default(ToString::to_string);

    assert!(
      about.chars().next().is_some_and(char::is_uppercase),
      "`{name}` has no one-line about, or it does not open with a capital: {about:?}"
    );

    for arg in command.get_arguments() {
      let id = arg.get_id();

      assert!(arg.get_help().is_some(), "`{name}` documents no help for `{id}`");

      for value in arg.get_value_names().into_iter().flatten() {
        // A file's extension may follow its name, as in `FILE.npz`.
        let stem = value.split('.').next().unwrap_or(value);

        assert!(
          !stem.chars().any(char::is_lowercase),
          "`{name} --{id}` names its value `{value}`: value names are upper case"
        );
      }
    }
  }
}

#[test]
fn the_dashboard_port_default_in_the_help_is_the_libraries() {
  let help = Cli::command()
    .find_subcommand_mut("dash")
    .map_or_default(|dash| dash.render_help().to_string());

  assert!(
    help.contains(&format!("[default: {}]", the::dash::http::DEFAULT_PORT)),
    "{help}"
  );
}

#[test]
fn a_closed_flag_lists_its_values_and_refuses_another_with_the_list() {
  for (line, value) in [
    (
      &[
        "the",
        "train",
        "run",
        "demo",
        "--dataset",
        "d",
        "--held-out",
        "S",
        "--feed",
        "fast",
      ][..],
      "resident",
    ),
    (
      &[
        "the",
        "train",
        "run",
        "demo",
        "--dataset",
        "d",
        "--held-out",
        "S",
        "--protocol",
        "kfold",
      ],
      "loso",
    ),
    (&["the", "embed", "3f2a9c1e", "--device", "gpu"], "metal"),
    (
      &[
        "the",
        "train",
        "matrix",
        "demo",
        "--dataset",
        "d",
        "--devices",
        "flex,gpu",
      ],
      "cuda",
    ),
  ] {
    let refused = Cli::try_parse_from(line).err();

    assert!(
      refused.is_some_and(|error| error.to_string().contains(value)),
      "{line:?} is refused with the values listed"
    );
  }
}
