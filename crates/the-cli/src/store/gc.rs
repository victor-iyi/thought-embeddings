//! `the store gc`: runs garbage collection and prints its report.

use std::process::ExitCode;
use std::time::Duration;

use color_eyre::eyre::Result;
use the::store::{Cancel, GcOptions, GcReport, Store, StoreError};

use crate::host::INTERRUPTED;
use crate::output::{emit, human_bytes};

/// Runs garbage collection and prints its report: kept, spared, (would be) removed, stale staging, old quarantine
/// and the fingerprint records of sources that are gone.
///
/// Nothing is deleted unless `apply` is set. With `json`, the [`GcReport`] is printed as JSON instead.
/// `staging_hours` is the age past which staging directories and quarantined artifacts are stale; it must be at most
/// [`MAX_STAGING_HOURS`], which the parser enforces.
///
/// Once `cancel` is set the collection stops before its next removal and the status is [`INTERRUPTED`]. What was
/// removed stays removed, and a rerun collects the rest.
///
/// # Errors
///
/// [`StoreError::GcRefused`] if any manifest or pin is unreadable (reachability cannot be known),
/// [`StoreError::Io`] if an entry cannot be listed or removed, or a JSON serialisation error.
///
/// [`MAX_STAGING_HOURS`]: super::MAX_STAGING_HOURS
/// [`StoreError::GcRefused`]: the::store::StoreError::GcRefused
/// [`StoreError::Io`]: the::store::StoreError::Io
pub(super) fn gc(store: &Store, apply: bool, staging_hours: u64, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let options = GcOptions {
    apply,
    staging_older_than: Duration::from_hours(staging_hours),
    ..GcOptions::default()
  };

  collect(store, options, json, cancel)
}

/// Runs one collection with `options` and prints its report, as [`gc`] describes.
///
/// # Errors
///
/// As [`gc`].
fn collect(store: &Store, options: GcOptions, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let report = match store.gc_cancellable(options, cancel) {
    Ok(report) => report,
    Err(StoreError::Cancelled) => {
      anstream::eprintln!("interrupted: what was removed stays removed; rerun to collect the rest");

      return Ok(ExitCode::from(INTERRUPTED));
    }
    Err(error) => return Err(error.into()),
  };

  if json {
    emit(&report)?;
  } else {
    println!("{}", line(&report));
  }

  Ok(ExitCode::SUCCESS)
}

/// The one line `the store gc` prints for `report`.
fn line(report: &GcReport) -> String {
  let verb = if report.applied { "removed" } else { "would remove" };

  format!(
    "kept {} (and spared {} recent or in use); {verb} {} artifacts ({}), {} stale staging, {} old quarantined and {} \
     records of sources that are gone",
    report.kept,
    report.spared,
    report.unreachable.len(),
    human_bytes(report.unreachable_bytes),
    report.stale_staging,
    report.old_quarantine,
    report.gone_sources
  )
}

#[cfg(test)]
mod tests {
  use the::store::{BoxError, Determinism, Recipe};

  use super::*;

  /// What each test returns: its first error fails it.
  type TestResult = Result<(), Box<dyn std::error::Error>>;

  #[test]
  fn the_line_counts_the_source_records_that_are_gone() {
    let report = GcReport {
      kept: 3,
      spared: 1,
      unreachable_bytes: 2048,
      stale_staging: 4,
      old_quarantine: 5,
      gone_sources: 7,
      ..GcReport::default()
    };

    assert_eq!(
      line(&report),
      "kept 3 (and spared 1 recent or in use); would remove 0 artifacts (2.0 KiB), 4 stale staging, 5 old \
       quarantined and 7 records of sources that are gone"
    );

    let applied = GcReport {
      applied: true,
      ..report
    };

    assert!(line(&applied).contains("; removed 0 artifacts"));
  }

  #[test]
  fn an_interrupted_collection_removes_nothing_more_and_exits_130() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let recipe = Recipe::new("test.gc", the::store::producer!("the-cli/test", 1));

    let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| -> Result<(), BoxError> {
      std::fs::write(dir.join("a.txt"), "unpinned")?;
      Ok(())
    })?;

    // No minimum age, applied: the artifact is unpinned and old enough, so only the interrupt can spare it.
    let everything = || GcOptions {
      apply: true,
      min_age: Duration::ZERO,
      ..GcOptions::default()
    };

    let cancel = Cancel::new();
    cancel.cancel();

    let status = collect(&store, everything(), false, &cancel)?;

    assert_eq!(status, ExitCode::from(INTERRUPTED));
    assert!(store.contains(&artifact.key()), "nothing was removed");

    // The same collection, not interrupted, removes it: the interrupt is what kept it.
    assert_eq!(collect(&store, everything(), false, &Cancel::new())?, ExitCode::SUCCESS);
    assert!(!store.contains(&artifact.key()));

    Ok(())
  }
}
