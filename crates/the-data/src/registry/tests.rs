//! Unit tests of the registry: the compiled file parses and agrees with the adapters, expected capabilities are
//! checked against the data's, and a record with a missing field or an unknown status is refused.

use super::*;
use crate::IMPLEMENTED;
use crate::support::TestResult;

/// A minimal registry record, with only the fields [`Entry`] requires.
const MINIMAL: &str = r#"
  [[dataset]]
  id = "tiny"
  name = "Tiny"
  status = "planned"
  tier = 2
  modality = "EEG"
  language = "en"
  subjects = 3
  access_url = "https://example.org"
"#;

#[test]
fn the_compiled_registry_parses_and_marks_every_adapter_implemented() -> TestResult {
  let entries = entries()?;
  assert!(entries.len() >= IMPLEMENTED.len());

  for id in IMPLEMENTED {
    let entry = entry(id)?.ok_or("an implemented dataset is in the registry")?;
    assert_eq!(entry.status, Status::Implemented);

    assert_eq!(
      entry.adapter,
      Some(crate::adapter(id)?.card().adapter),
      "{id}: the registry names the adapter its card does"
    );
  }

  assert_eq!(
    entries.iter().filter(|e| e.status == Status::Implemented).count(),
    IMPLEMENTED.len()
  );

  Ok(())
}

#[test]
fn every_registry_id_is_unique_and_every_listed_capability_is_a_real_one() -> TestResult {
  let entries = entries()?;
  let mut ids: Vec<&str> = entries.iter().map(|e| e.id.as_str()).collect();
  ids.sort_unstable();
  ids.dedup();

  assert_eq!(ids.len(), entries.len(), "an id is listed twice");

  for entry in &entries {
    for name in &entry.capabilities {
      assert!(
        Capability::from_name(name).is_some(),
        "{}: {name:?} is not a capability",
        entry.id
      );
    }
  }

  Ok(())
}

#[test]
fn unmet_lists_expected_capabilities_the_data_lacks_and_refuses_an_unlisted_dataset() -> TestResult {
  let all: Vec<Capability> = Capability::ALL.to_vec();
  assert_eq!(unmet("zuco1", &all)?, Vec::<String>::new());

  let unmet = unmet("zuco1", &[Capability::TextSentence])?;
  assert!(unmet.contains(&"neural.fixation".to_owned()) && !unmet.contains(&"text.sentence".to_owned()));

  assert!(
    matches!(super::unmet("no-such-dataset", &[]), Err(IngestError::UnknownDataset { dataset, .. }) if dataset == "no-such-dataset"),
    "a dataset the registry does not list is an error, not a vacuous pass"
  );

  Ok(())
}

#[test]
fn an_expected_name_that_is_no_capability_is_always_unmet_and_order_is_kept() {
  let expected = ["text.word", "text.wrod", "text.sentence"].map(str::to_owned);

  let unmet = missing(&expected, &Capability::ALL);

  assert_eq!(unmet, ["text.wrod"]);

  assert_eq!(
    missing(&expected, &[]),
    expected,
    "nothing computed: everything unmet, in order"
  );
}

#[test]
fn the_status_names_are_unchanged() -> TestResult {
  assert_eq!(
    serde_json::to_string(&Status::ALL)?,
    r#"["implemented","planned","candidate"]"#
  );

  Ok(())
}

#[test]
fn a_status_name_is_the_name_the_registry_file_uses() -> TestResult {
  for status in Status::ALL {
    let parsed: Status = toml::Value::String(status.name().to_owned()).try_into()?;
    assert_eq!(parsed, status);
  }

  Ok(())
}

#[test]
fn optional_fields_default_to_empty_and_required_ones_are_enforced() -> Result<(), String> {
  let entries = parse(MINIMAL)?;

  assert_eq!(entries.len(), 1);

  let tiny = &entries[0];

  assert_eq!(
    (tiny.id.as_str(), tiny.status, tiny.tier, tiny.subjects),
    ("tiny", Status::Planned, 2, 3)
  );

  assert!(tiny.paradigm.is_empty() && tiny.capabilities.is_empty() && tiny.properties.is_empty());
  assert_eq!(tiny.license_and_access, "");

  let without_url = MINIMAL.replace("access_url = \"https://example.org\"", "");
  let reason = parse(&without_url).expect_err("access_url is required");

  assert!(reason.contains("access_url"), "{reason}");

  Ok(())
}

#[test]
fn an_unknown_status_is_refused_not_read_as_another() {
  let reason = parse(&MINIMAL.replace("\"planned\"", "\"shipped\"")).expect_err("no such status");

  assert!(reason.contains("shipped"), "{reason}");
}
