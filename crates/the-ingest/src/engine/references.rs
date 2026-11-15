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
mod tests {
  use std::fs;

  use the_store::Key;

  use super::{Reference, check_references, stem};
  use crate::IngestError;
  use crate::index::{ParityStatus, SourceIndex, SourceRecord, UnitRecord};

  /// A source index of units named `names`, each of one source file whose BLAKE3 is all `0x11`.
  fn index(names: &[&str]) -> SourceIndex {
    let units = names
      .iter()
      .map(|name| UnitRecord {
        name: (*name).to_owned(),
        subject: "S".to_owned(),
        session: None,
        task: None,
        sources: vec![SourceRecord {
          path: (*name).to_owned(),
          blake3: Key::from_bytes([0x11; 32]),
          bytes: 1,
        }],
        native: None,
        groups: std::collections::BTreeMap::new(),
        bytes: std::collections::BTreeMap::new(),
        summary: serde_json::Value::Null,
        digest: None,
        parity: ParityStatus::Unchecked,
      })
      .collect();

    SourceIndex {
      dataset: "toy".to_owned(),
      native: None,
      verified: false,
      units,
    }
  }

  #[test]
  fn each_units_reference_is_found_or_reported_absent_in_the_indexs_order() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("b.json"), b"digest")?;

    let found = check_references(&index(&["a.mat", "b.mat", "c.mat"]), dir.path())?;

    let expected: Vec<Reference> = [("a.json", false), ("b.json", true), ("c.json", false)]
      .into_iter()
      .map(|(name, present)| Reference {
        path: dir.path().join(name),
        present,
      })
      .collect();

    assert_eq!(found, expected);

    Ok(())
  }

  #[test]
  fn of_several_stale_references_the_first_in_the_indexs_order_is_reported() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let other = Key::from_bytes([0x22; 32]);

    for stem in ["a", "b", "c", "d"] {
      fs::write(dir.path().join(format!("{stem}.json")), b"digest")?;
    }

    // Every unit but the first has a sidecar naming another source.
    for stem in ["b", "c", "d"] {
      fs::write(
        dir.path().join(format!("{stem}.source.json")),
        format!(r#"{{"source_blake3": "{other}"}}"#),
      )?;
    }

    // Asked many times, since the units are checked side by side: the answer must not depend on which finished first.
    for _ in 0..32 {
      let refused = check_references(&index(&["a.mat", "b.mat", "c.mat", "d.mat"]), dir.path());

      assert!(
        matches!(&refused, Err(IngestError::StaleReference { file, .. }) if file == "b.mat"),
        "{refused:?}"
      );
    }

    Ok(())
  }

  #[test]
  fn a_reference_is_named_by_the_unit_name_without_its_extension() {
    assert_eq!(stem("resultsZAB_SR.mat"), "resultsZAB_SR");
    assert_eq!(stem("sub-01_task-read.tar.gz"), "sub-01_task-read.tar");
    assert_eq!(stem("plain"), "plain");
  }
}
