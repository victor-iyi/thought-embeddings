//! Unit tests of the telemetry hand-over, the stores a command opens, and how the process closes.

use std::path::Path;

use clap::Parser as _;
use color_eyre::eyre::eyre;

use super::*;
use crate::tests::TestResult;

#[test]
fn the_telemetry_guard_is_released_once() {
  *TELEMETRY.lock().unwrap_or_else(PoisonError::into_inner) = Some(telemetry::Guard::default());

  assert!(
    release_telemetry().is_some(),
    "the interrupt handler can take the guard"
  );

  assert!(release_telemetry().is_none(), "and nothing is dropped twice");
}

/// The command line `the --store STORE store status`, with `remote` as the tier the flags and environment named.
fn cli(store: &Path, remote: Option<&Path>) -> Result<Cli, clap::Error> {
  let mut cli = Cli::try_parse_from(["the", "--store", &store.to_string_lossy(), "store", "status"])?;
  cli.remote = remote.map(Path::to_path_buf);

  Ok(cli)
}

/// Whether `store` has a background publisher, as its `Debug` shows it (the store has no accessor).
fn has_publisher(store: &Store) -> bool {
  format!("{store:?}").contains("publisher: true")
}

#[test]
fn a_store_with_a_remote_has_a_publisher_and_a_local_one_has_none() -> TestResult {
  let work = tempfile::tempdir()?;
  let remote = work.path().join("tier");
  std::fs::create_dir(&remote)?;

  let tiered = cli(&work.path().join("a"), Some(&remote))?;
  let local = cli(&work.path().join("b"), None)?;

  assert!(
    has_publisher(&open_store(&tiered)?),
    "a tier is uploaded to in the background"
  );
  assert!(!has_publisher(&open_store(&local)?), "no tier, nothing to upload to");
  assert!(
    !has_publisher(&open_local_store(&tiered)?),
    "the local store is tierless whatever `--remote` says"
  );

  Ok(())
}

#[test]
fn a_train_store_with_a_remote_has_no_publisher_of_the_clis() -> TestResult {
  let work = tempfile::tempdir()?;
  let remote = work.path().join("tier");
  std::fs::create_dir(&remote)?;

  let mut tiered = cli(&work.path().join("a"), Some(&remote))?;
  tiered.remote_asked = true;

  let store = crate::train::store(&tiered)?;

  assert!(!has_publisher(&store), "a matrix worker attaches its own");
  assert!(!has_publisher(&open_store_without_publisher(&tiered)?));

  Ok(())
}

#[test]
fn close_takes_the_opened_store_once() -> TestResult {
  let work = tempfile::tempdir()?;
  let first = Store::open(work.path().join("first"))?;
  let second = Store::open(work.path().join("second"))?;
  let slot = Mutex::new(None);

  remember(&slot, &first);
  remember(&slot, &second);

  let kept = slot
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .as_ref()
    .map(|store| store.root().to_path_buf());

  assert_eq!(kept.as_deref(), Some(first.root()), "the first store stays");

  close_slot(&slot, &Cancel::new(), CLOSE_LIMIT)?;

  assert!(
    slot.lock().unwrap_or_else(PoisonError::into_inner).is_none(),
    "taken by the close"
  );

  close_slot(&slot, &Cancel::new(), CLOSE_LIMIT)?;

  Ok(())
}

#[test]
fn a_failed_upload_turns_a_successful_command_into_status_1_naming_the_store_push() {
  let ended = exit_after_close(Ok(ExitCode::SUCCESS), false, Err(eyre!("tier is full")));
  let error = ended.expect_err("a command whose upload failed did not succeed");

  assert!(error.to_string().contains("the store push"), "{error}");
  assert!(
    format!("{error:#}").contains("tier is full"),
    "the upload's own error is kept: {error:#}"
  );

  assert_eq!(
    exit_after_close(Ok(ExitCode::SUCCESS), false, Ok(())).ok(),
    Some(ExitCode::SUCCESS),
    "no failure, no change"
  );
}

#[test]
fn a_failed_or_interrupted_command_keeps_its_status_when_an_upload_also_failed() {
  let upload = || Err(eyre!("tier is full"));

  assert_eq!(
    exit_after_close(Ok(ExitCode::from(3)), false, upload()).ok(),
    Some(ExitCode::from(3)),
    "stopped by a request"
  );

  assert_eq!(
    exit_after_close(Ok(ExitCode::from(INTERRUPTED)), true, upload()).ok(),
    Some(ExitCode::from(INTERRUPTED)),
    "interrupted"
  );

  assert_eq!(
    exit_after_close(Ok(ExitCode::SUCCESS), true, upload()).ok(),
    Some(ExitCode::SUCCESS),
    "a result taken after an interrupt is the command's to name"
  );

  let failed = exit_after_close(Err(eyre!("the command's own error")), false, upload());

  assert_eq!(
    failed.expect_err("still an error").to_string(),
    "the command's own error"
  );
}
