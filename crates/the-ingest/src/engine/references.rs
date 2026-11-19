//! The folder of reference digests a parity check reads: how a unit's reference is named, and the checks that refuse
//! a folder before any work.

use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::Deserialize;
use the_adapter::IngestError;
use the_store::Key;

use crate::index::{SourceIndex, UnitRecord};
use crate::util::read_json;

/// Where a unit's reference digest is looked for, and whether it is there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Reference {
  /// `<stem>.json` in the reference folder.
  pub(super) path: PathBuf,
  /// Whether the folder holds it.
  pub(super) present: bool,
}

/// The sidecar an independent reader writes beside each reference digest: which source it was computed from.
#[derive(Debug, Clone, Deserialize)]
struct ReferenceSource {
  /// BLAKE3 of the source file the reference digest was computed from.
  source_blake3: Key,
}

/// `<stem>` of a unit name `<stem>.<ext>`: the name of its reference digest `<stem>.json`.
pub(super) fn stem(name: &str) -> &str {
  name.rsplit_once('.').map_or(name, |(stem, _)| stem)
}

/// Finds each unit's reference digest, and refuses a reference folder before any work is done on it.
///
/// A folder is refused if it does not exist, holds no reference for any unit, or holds one computed from another
/// source. Returns, per unit of `index` and in its order, the unit's reference digest `<stem>.json`, present or not.
///
/// # Errors
///
/// [`IngestError::NoReferences`], [`IngestError::StaleReference`], or [`IngestError::Io`] or [`IngestError::Json`]
/// if a sidecar cannot be read. Of several units at fault, the first in the index's order is reported.
pub(super) fn check_references(index: &SourceIndex, references: &Path) -> Result<Vec<Reference>, IngestError> {
  if !references.is_dir() {
    return Err(IngestError::NoReferences {
      dir: references.to_path_buf(),
      reason: "it is not a directory".to_owned(),
    });
  }

  // A unit costs two or three lookups in a folder that may be mounted from elsewhere: all units are asked at once.
  let found: Vec<Result<Reference, IngestError>> = index
    .units
    .par_iter()
    .map(|unit| {
      let stem = stem(&unit.name);
      check_reference_source(unit, &references.join(format!("{stem}.source.json")))?;

      let path = references.join(format!("{stem}.json"));
      let present = path.is_file();

      Ok(Reference { path, present })
    })
    .collect();

  let found = found.into_iter().collect::<Result<Vec<_>, _>>()?;

  if found.iter().any(|reference| reference.present) {
    return Ok(found);
  }

  Err(IngestError::NoReferences {
    dir: references.to_path_buf(),
    reason: format!(
      "it holds no reference digest <stem>.json for any of the {} units",
      index.units.len()
    ),
  })
}

// A reference digest computed from another source than the indexed one would fail parity for no fault of the parse,
// or (were the digests ever to collide) vouch for a file it never read; references without a sidecar are accepted.
/// Refuses a reference whose sidecar names a source file other than one of `unit`'s.
///
/// # Errors
///
/// [`IngestError::StaleReference`], or [`IngestError::Io`] or [`IngestError::Json`] if the sidecar cannot be read.
fn check_reference_source(unit: &UnitRecord, sidecar: &Path) -> Result<(), IngestError> {
  if !sidecar.is_file() {
    return Ok(());
  }

  let source: ReferenceSource = read_json(sidecar)?;

  if unit.sources.iter().any(|s| s.blake3 == source.source_blake3) {
    return Ok(());
  }

  Err(IngestError::StaleReference {
    file: unit.name.clone(),
    sidecar: sidecar.to_path_buf(),
    theirs: source.source_blake3,
    ours: unit.sources.first().map_or(Key::from_bytes([0; 32]), |s| s.blake3),
  })
}

#[cfg(test)]
mod tests;
