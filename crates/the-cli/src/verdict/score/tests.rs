//! Tests of the query sets `the verdict score` builds: the pooled set has no name, so no subject can be mistaken for it.

use clap::{Args as _, FromArgMatches as _};
use the::verdict::{FLOOR_FORMS, ReadingColumns, Readings};

use super::{Args, model_fit, scopes};
use crate::tests::TestResult;

/// The options a command line names.
fn parse(line: &[&str]) -> Result<Args, clap::Error> {
  let command = Args::augment_args(clap::Command::new("score"));
  let matches = command.try_get_matches_from(line)?;

  Args::from_arg_matches(&matches)
}

/// Two subjects, one of them called `all`, with two readings each.
fn readings() -> Result<Readings, Box<dyn std::error::Error>> {
  Ok(Readings::new(ReadingColumns {
    subjects: vec!["all".into(), "B".into()],
    tasks: vec!["read".into()],
    subject: vec![0, 0, 1, 1],
    task: vec![0; 4],
    stimulus: vec![11, 12, 11, 12],
    length: vec![5, 7, 5, 7],
    recording: None,
  })?)
}

#[test]
fn a_subject_called_all_is_a_held_out_subject_and_the_pooled_set_is_unnamed() -> TestResult {
  let readings = readings()?;

  let held = parse(&[
    "score",
    "--embeddings",
    "x.npz",
    "--holdout",
    "all",
    "--trained-on-all-but-holdout",
  ])?;
  let [(name, rows)] = scopes(&readings, &held)?.try_into().map_err(|_| "one query set")?;

  assert_eq!((name.as_deref(), rows), (Some("all"), vec![0, 1]));
  assert!(
    model_fit(&readings, &held, name.as_deref()).is_ok(),
    "the subject is held out"
  );

  let pooled = parse(&["score", "--embeddings", "x.npz"])?;
  let [(name, rows)] = scopes(&readings, &pooled)?.try_into().map_err(|_| "one query set")?;

  assert_eq!((name, rows), (None, vec![0, 1, 2, 3]));

  Ok(())
}

#[test]
fn loso_names_every_subject_including_one_called_all() -> TestResult {
  let loso = parse(&["score", "--embeddings", "x.npz", "--loso"])?;
  let names: Vec<_> = scopes(&readings()?, &loso)?.into_iter().map(|(name, _)| name).collect();

  assert_eq!(names, [Some("all".to_owned()), Some("B".to_owned())]);

  Ok(())
}

#[test]
fn the_floors_help_names_every_form_and_the_position_default() -> TestResult {
  let command = Args::augment_args(clap::Command::new("score"));
  let floors = command
    .get_arguments()
    .find(|argument| argument.get_id() == "floors")
    .ok_or("no --floors")?;
  let help = floors.get_help().map(ToString::to_string).ok_or("no help")?;

  assert!(help.contains(FLOOR_FORMS), "{help}");
  assert!(help.contains("position, and each signature"), "{help}");

  Ok(())
}
