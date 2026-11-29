//! One unit's check: its native digest, computed once, compared with its reference digest.
//!
//! # Examples
//!
//! Shown in use by [`verify`](crate::verify), through the test
//! `verify_reports_each_unit_as_passed_failed_or_missing_and_the_gate_follows` in `tests/engine/verify.rs`.

use std::fs;
use std::io::Read as _;

use serde::Deserialize;
use the_adapter::{IngestError, Parity};
use the_store::{Cancel, Determinism, Recipe, Store, StoreError};
use tracing::{info, warn};

use super::UnitParity;
use crate::engine::recipes::digest_recipe;
use crate::engine::references::Reference;
use crate::engine::{DIGEST_FILE, PARITY_FILE, PARITY_KIND, TARGET};
use crate::index::{ParityStatus, UnitRecord};
use crate::util::{box_error, read_json};

/// The pass/fail summary every parity report carries.
#[derive(Debug, Clone, Deserialize)]
struct ParityCounts {
  /// Whether every pattern matched.
  pass: bool,
  /// Patterns that matched.
  matched: u64,
  /// Patterns that did not.
  mismatched: u64,
}

/// One unit's digest (computed once per native artifact) compared with its reference, if the folder has one.
///
/// Returns the unit's record with its digest and parity set, and its result for the summary. A unit whose reference
/// is not there comes back as it was.
///
/// # Errors
///
/// [`IngestError::NotBuilt`] if the unit has no native artifact, [`IngestError::MissingArtifact`] if it is gone and
/// its digest must be computed, [`IngestError::Io`] or [`IngestError::Json`] if the reference or the report cannot
/// be read, [`IngestError::Store`] if the reference changes while it is compared, the parity's own error,
/// [`IngestError::Cancelled`].
pub(super) fn check_unit(
  store: &Store,
  parity: &dyn Parity,
  unit: &UnitRecord,
  reference: &Reference,
  cancel: &Cancel,
) -> Result<(UnitRecord, UnitParity), IngestError> {
  // `run` checks the flag before handing out a unit; this closes the gap between that check and the work.
  cancel.check()?;

  let Reference {
    path: reference,
    present,
  } = reference;

  if !present {
    warn!(target: TARGET, unit = %unit.name, reference = %reference.display(), "no reference digest; parity unchanged");

    let result = UnitParity {
      name: unit.name.clone(),
      reference: None,
      status: unit.parity.clone(),
      outcome: None,
    };

    return Ok((unit.clone(), result));
  }

  let key = unit.native.ok_or_else(|| IngestError::NotBuilt(unit.name.clone()))?;
  let recipe = digest_recipe(parity, key);

  // Getting an artifact verifies it (and fetches it, if only a remote tier has it): only a digest that must be
  // computed pays for that. One the store already holds is taken as it is, and the artifact stays unopened.
  let open = || store.get(&key)?.ok_or(IngestError::MissingArtifact(key));

  let held = if store.contains(&recipe.key()) {
    None
  } else {
    Some(open()?)
  };

  let (digest, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    // A digest the store held and then could not serve is computed after all.
    let native = match held {
      Some(native) => native,
      None => open().map_err(box_error)?,
    };

    let bytes = parity.digest(&native, cancel).map_err(box_error)?;
    fs::write(dir.join(DIGEST_FILE), bytes)?;

    Ok(())
  })?;

  // The comparison is keyed by the reference's content. The store caches that fingerprint under the file's stamp, so
  // an unchanged reference is neither read nor hashed again, and its bytes are read only if the comparison must run.
  // A reference the store does not know is read once: hashed as it is read, its bytes kept for the comparison.
  let (theirs, read) = if let Some(theirs) = store.cached_fingerprint(reference)? {
    (theirs, None)
  } else {
    let mut source = store.open_source(reference)?;
    let mut bytes = Vec::with_capacity(usize::try_from(source.len()).unwrap_or(0));

    source
      .read_to_end(&mut bytes)
      .map_err(|error| IngestError::io(reference, error))?;

    (source.finish()?, Some(bytes))
  };

  let recipe = Recipe::new(PARITY_KIND, parity.producer())
    .input(digest.key())
    .params(&serde_json::json!({ "reference_blake3": theirs }))?;

  let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    let ours = fs::read(digest.path(DIGEST_FILE)?)?;

    let bytes = if let Some(bytes) = read {
      bytes
    } else {
      let bytes = fs::read(reference).map_err(|source| box_error(IngestError::io(reference, source)))?;

      // Compared under the key of other bytes, a report would vouch for a reference it never read. The fingerprint is
      // cached under the file's stamp, so a rewrite since the lookup shows as one no longer cached.
      if store.cached_fingerprint(reference)? != Some(theirs) {
        return Err(StoreError::SourceChanged(reference.clone()).into());
      }

      bytes
    };

    let compared = parity.compare(&ours, &bytes).map_err(box_error)?;
    fs::write(dir.join(PARITY_FILE), compared.report)?;

    Ok(())
  })?;

  let counts: ParityCounts = read_json(&artifact.path(PARITY_FILE)?)?;
  let patterns = counts.matched + counts.mismatched;

  let status = if counts.pass {
    info!(target: TARGET, unit = %unit.name, patterns, "parity: every pattern matches");

    ParityStatus::Pass {
      key: artifact.key(),
      patterns,
    }
  } else {
    warn!(target: TARGET, unit = %unit.name, mismatched = counts.mismatched, "parity: patterns differ");

    ParityStatus::Fail {
      key: artifact.key(),
      patterns,
      mismatched: counts.mismatched,
    }
  };

  let record = UnitRecord {
    digest: Some(digest.key()),
    parity: status.clone(),
    ..unit.clone()
  };

  let result = UnitParity {
    name: unit.name.clone(),
    reference: Some(reference.clone()),
    status,
    outcome: Some(outcome),
  };

  Ok((record, result))
}
