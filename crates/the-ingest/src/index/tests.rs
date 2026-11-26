//! Tests of the source index: the gate, the parity states, the stored JSON shape, and the pinned index.

use super::*;

#[test]
fn the_gate_passes_only_a_verified_index_whose_every_unit_passed() {
  let units = [
    ("a", ParityState::Pass),
    ("b", ParityState::Unchecked),
    ("c", ParityState::Fail),
  ];

  assert!(require_verified(true, units[..1].iter().copied()).is_ok());
  assert!(require_verified(false, units[..1].iter().copied()).is_err());

  match require_verified(true, units) {
    Err(IngestError::Unverified { unchecked, failed }) => {
      assert_eq!(unchecked, ["b"]);
      assert_eq!(failed, ["c"]);
    }
    other => panic!("expected Unverified, got {other:?}"),
  }

  assert_eq!("fail".parse::<ParityState>().ok(), Some(ParityState::Fail));
  assert!("passed".parse::<ParityState>().is_err());
}

/// A unit named `name` with one source of `bytes` bytes and parity `parity`.
fn unit(name: &str, bytes: u64, parity: ParityStatus) -> UnitRecord {
  UnitRecord {
    name: name.to_owned(),
    subject: name.to_owned(),
    session: None,
    task: None,
    sources: vec![SourceRecord {
      path: format!("{name}.mat"),
      blake3: Key::from(blake3::hash(name.as_bytes())),
      bytes,
    }],
    native: None,
    groups: BTreeMap::new(),
    bytes: BTreeMap::new(),
    summary: serde_json::Value::Null,
    digest: None,
    parity,
  }
}

#[test]
fn a_status_reduces_to_its_state_and_names_its_evidence() {
  let key = Key::from(blake3::hash(b"parity"));

  let statuses = [
    (ParityStatus::Unchecked, ParityState::Unchecked, None),
    (ParityStatus::Pass { key, patterns: 3 }, ParityState::Pass, Some(key)),
    (
      ParityStatus::Fail {
        key,
        patterns: 3,
        mismatched: 1,
      },
      ParityState::Fail,
      Some(key),
    ),
  ];

  for (status, state, evidence) in statuses {
    assert_eq!((status.state(), status.key()), (state, evidence), "{status:?}");
  }

  for (text, state) in [
    ("unchecked", ParityState::Unchecked),
    ("pass", ParityState::Pass),
    ("fail", ParityState::Fail),
  ] {
    assert_eq!(text.parse::<ParityState>().ok(), Some(state));
  }

  assert!(matches!("Pass".parse::<ParityState>(), Err(IngestError::UnknownParityState(text)) if text == "Pass"));
  assert_eq!(
    "Pass".parse::<ParityState>().map_err(|error| error.to_string()),
    Err(r#"unknown parity state "Pass": expected 'unchecked', 'pass' or 'fail'"#.to_owned())
  );
}

// The source index is an artifact readers outside Rust (the Python package) parse: its JSON shape is a format.
#[test]
fn a_status_is_stored_as_a_tagged_object_and_reads_back_unchanged() -> Result<(), serde_json::Error> {
  let key = Key::from(blake3::hash(b"parity"));

  let fail = ParityStatus::Fail {
    key,
    patterns: 7,
    mismatched: 2,
  };

  let json = serde_json::to_value(&fail)?;
  assert_eq!(json["state"], "fail");

  assert_eq!(
    (json["patterns"].as_u64(), json["mismatched"].as_u64()),
    (Some(7), Some(2))
  );

  assert_eq!(serde_json::from_value::<ParityStatus>(json)?, fail);

  assert_eq!(
    serde_json::to_value(ParityStatus::Unchecked)?,
    serde_json::json!({ "state": "unchecked" })
  );

  Ok(())
}

#[test]
fn optional_unit_fields_are_omitted_when_absent_and_default_when_missing() -> Result<(), serde_json::Error> {
  let record = unit("a", 10, ParityStatus::Unchecked);
  let json = serde_json::to_value(&record)?;

  for absent in ["session", "task", "native", "digest"] {
    assert!(json.get(absent).is_none(), "{absent} is written although absent");
  }

  let mut minimal = json;

  if let Some(object) = minimal.as_object_mut() {
    object.remove("groups");
    object.remove("bytes");
    object.remove("summary");
  }

  assert_eq!(serde_json::from_value::<UnitRecord>(minimal)?, record);

  Ok(())
}

#[test]
fn an_index_finds_a_unit_by_name_and_sums_its_sources() {
  let key = Key::from(blake3::hash(b"parity"));

  let mut index = SourceIndex {
    dataset: "d".to_owned(),
    native: None,
    verified: true,
    units: vec![
      unit("a", 10, ParityStatus::Pass { key, patterns: 1 }),
      unit("b", 20, ParityStatus::Pass { key, patterns: 1 }),
      unit("c", 30, ParityStatus::Pass { key, patterns: 1 }),
    ],
  };

  index.units[1].sources.push(SourceRecord {
    path: "b2.mat".to_owned(),
    blake3: key,
    bytes: 5,
  });

  assert_eq!(index.unit("b").map(UnitRecord::source_bytes), Some(25));
  assert_eq!(index.unit("c").map(|u| u.name.as_str()), Some("c"));
  assert!(index.unit("bb").is_none() && index.unit("").is_none());
  assert!(index.all_pass() && index.require_verified().is_ok());

  index.verified = false;
  assert!(index.all_pass(), "every unit still passed");

  assert!(
    matches!(index.require_verified(), Err(IngestError::Unverified { unchecked, failed }) if unchecked.is_empty() && failed.is_empty())
  );

  index.verified = true;
  index.units[2].parity = ParityStatus::Unchecked;

  assert!(!index.all_pass());
  assert!(matches!(index.require_verified(), Err(IngestError::Unverified { unchecked, .. }) if unchecked == ["c"]));
}

#[test]
fn an_empty_verified_index_passes_the_gate() {
  assert!(require_verified(true, []).is_ok());
  assert!(require_verified(false, []).is_err());
}

#[test]
fn pins_are_named_by_kind_and_dataset() {
  assert_eq!(source_pin("zuco1"), "source.zuco1");
  assert_eq!(dataset_pin(&the_ir::DatasetId::from_static("zuco1")), "dataset.zuco1");
}

#[test]
fn a_store_with_nothing_pinned_has_no_source_and_the_gate_says_not_built() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;

  assert!(pinned_source(&store, "d")?.is_none());
  assert!(matches!(verified_source(&store, "d"), Err(IngestError::NotBuilt(dataset)) if dataset == "d"));

  Ok(())
}
