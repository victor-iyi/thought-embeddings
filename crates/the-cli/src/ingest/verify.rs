//! `the ingest verify`: checks every unit against an independent reader's digests and chooses the exit status.

use std::path::Path;
use std::process::ExitCode;

use color_eyre::eyre::Result;
use serde::Serialize;
use the::ingest::{Adapter, IngestError, Options, ParityStatus, source_pin};
use the::store::{Key, Outcome, Store};

use super::index::parity_text;
use crate::output::emit;

/// What a verification found, as `--json` prints it.
#[derive(Debug, Serialize)]
struct VerifyReport<'a> {
  /// The republished source index artifact.
  source: Key,
  /// The dataset index republished with the new verification; `null` if none was.
  dataset: Option<Key>,
  /// Whether every unit of the source has passed its parity check.
  verified: bool,
  /// Units compared in this run.
  checked: usize,
  /// Units compared in this run that did not match their reference.
  failed: usize,
  /// Units the reference folder holds no digest for.
  missing: &'a [&'a str],
  /// Units that failed earlier and had no reference to be rechecked against.
  carried_failures: &'a [&'a str],
  /// Every unit, sorted by name.
  units: Vec<UnitReport<'a>>,
}

/// One unit of a [`VerifyReport`].
#[derive(Debug, Serialize)]
struct UnitReport<'a> {
  /// The unit's name.
  name: &'a str,
  /// The reference digest compared; `null` if the folder has none for this unit.
  reference: Option<&'a Path>,
  /// The unit's parity now.
  status: &'a ParityStatus,
  /// How the parity artifact was obtained; `null` if no comparison ran.
  outcome: Option<Outcome>,
}

/// Verifies every unit against the reference digests in `references`, prints the result and chooses the exit status.
///
/// `references` is a folder of `<stem>.json` digests. With `json`, a [`VerifyReport`] is printed instead of the text:
/// the counts and every unit.
///
/// A partial check never reads as a pass. [`VerifySummary::require`](the::ingest::VerifySummary::require) decides,
/// and its refusal is printed on stderr and fails the run (exit 1) in three cases:
///
/// - a unit has no reference, unless `allow_missing` (the dataset then stays unverified);
/// - a checked unit fails;
/// - a unit that was not rechecked here failed earlier.
///
/// # Errors
///
/// Whatever [`the::ingest::verify`] returns (nothing built yet, `references` not a directory, an unreadable digest,
/// an I/O error or cancellation), or the JSON report's write failure.
pub(super) fn verify(
  store: &Store,
  adapter: &dyn Adapter,
  references: &Path,
  allow_missing: bool,
  options: &Options,
  json: bool,
) -> Result<ExitCode> {
  let summary = the::ingest::verify(store, adapter, references, options)?;
  let (checked, failed, missing) = (summary.checked(), summary.failed(), summary.missing());

  // Units with no reference this run keep their earlier status, which may be a failure.
  let carried_failures: Vec<&str> = summary
    .units
    .iter()
    .filter(|u| u.reference.is_none() && matches!(u.status, ParityStatus::Fail { .. }))
    .map(|u| u.name.as_str())
    .collect();

  if json {
    emit(&VerifyReport {
      source: summary.source_key,
      dataset: summary.dataset,
      verified: summary.source.verified,
      checked,
      failed,
      missing: &missing,
      carried_failures: &carried_failures,
      units: summary
        .units
        .iter()
        .map(|unit| UnitReport {
          name: &unit.name,
          reference: unit.reference.as_deref(),
          status: &unit.status,
          outcome: unit.outcome,
        })
        .collect(),
    })?;
  } else {
    for unit in &summary.units {
      match (&unit.reference, &unit.status) {
        (None, _) => println!("{:<24} no reference digest", unit.name),
        (Some(_), status) => {
          println!("{:<24} {}", unit.name, parity_text(status));

          if let ParityStatus::Fail { key, .. } = status
            && let Ok(Some(artifact)) = store.get(key)
          {
            println!("    the comparison: {}", artifact.dir.join("parity.json").display());
          }
        }
      }
    }

    println!(
      "{} of {checked} checked units pass; source index {} pinned as `{}`, {}",
      checked - failed,
      summary.source_key,
      source_pin(adapter.id()),
      if summary.source.verified {
        "verified"
      } else {
        "UNVERIFIED"
      }
    );

    if !carried_failures.is_empty() {
      println!(
        "failed earlier and not rechecked (no reference here): {}",
        carried_failures.join(", ")
      );
    }
  }

  let Err(refusal) = summary.require(allow_missing) else {
    return Ok(ExitCode::SUCCESS);
  };

  anstream::eprintln!("error: {}", refused(&refusal));

  Ok(ExitCode::FAILURE)
}

/// The text of a refused check: the engine's message, and how to accept a partial check when references are missing.
fn refused(refusal: &IngestError) -> String {
  match refusal {
    IngestError::ParityIncomplete { missing, .. } if !missing.is_empty() => {
      format!("{refusal} (pass --allow-missing to accept a partial check)")
    }
    other => other.to_string(),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A refusal of a check over three units, with these units missing a reference and these failed.
  fn refusal(missing: &[&str], failed: &[&str]) -> IngestError {
    let names = |units: &[&str]| units.iter().map(|&unit| unit.to_owned()).collect();

    IngestError::ParityIncomplete {
      total: 3,
      missing: names(missing),
      failed: names(failed),
    }
  }

  #[test]
  fn a_refusal_for_missing_references_says_how_to_accept_a_partial_check() {
    assert_eq!(
      refused(&refusal(&["b.csv"], &["a.csv"])),
      "1 of 3 units have no reference digest: b.csv; parity failed for a.csv \
       (pass --allow-missing to accept a partial check)"
    );
  }

  #[test]
  fn a_refusal_for_failed_units_alone_offers_no_way_around_it() {
    assert_eq!(refused(&refusal(&[], &["a.csv"])), "parity failed for a.csv");
  }
}
