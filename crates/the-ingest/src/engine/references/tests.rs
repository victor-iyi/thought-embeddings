//! Tests of the reference checks: which sidecars name a unit and how a stale one is reported.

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
