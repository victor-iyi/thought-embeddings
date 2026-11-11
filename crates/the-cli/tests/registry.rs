//! The dataset registry stays usable: unique ids, known statuses and capabilities, sources a reader can follow, and
//! exactly the implemented datasets marked `implemented`.

use std::collections::HashSet;

use the::data::IMPLEMENTED;
use the::ir::Capability;
use toml::{Table, Value};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Statuses a dataset can have.
const STATUSES: [&str; 3] = ["implemented", "planned", "candidate"];

/// Text fields every record carries, non-empty.
const REQUIRED_TEXT: [&str; 10] = [
  "id",
  "name",
  "status",
  "confidence",
  "modality",
  "language",
  "subjects_note",
  "access_url",
  "relevance",
  "adapter_notes",
];

fn registry() -> Result<Table, Box<dyn std::error::Error>> {
  let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../datasets/registry.toml");

  Ok(std::fs::read_to_string(path)?.parse()?)
}

fn text<'a>(table: &'a Table, key: &str) -> Option<&'a str> {
  table
    .get(key)
    .and_then(Value::as_str)
    .filter(|value| !value.trim().is_empty())
}

fn strings<'a>(table: &'a Table, key: &str) -> Vec<&'a str> {
  table
    .get(key)
    .and_then(Value::as_array)
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .collect()
}

fn datasets(registry: &Table) -> Result<Vec<&Table>, &'static str> {
  Ok(
    registry["dataset"]
      .as_array()
      .ok_or("dataset must be an array")?
      .iter()
      .filter_map(Value::as_table)
      .collect(),
  )
}

#[test]
fn every_record_is_complete_and_its_id_is_unique() -> TestResult {
  let registry = registry()?;
  assert_eq!(registry["schema"].as_integer(), Some(1));

  let datasets = datasets(&registry)?;

  assert!(
    datasets.iter().any(|d| text(d, "id") == Some("zuco1")),
    "the primary dataset is listed"
  );

  let mut ids = HashSet::new();

  for dataset in &datasets {
    let id = text(dataset, "id").ok_or("every dataset has an id")?;
    assert!(ids.insert(id), "{id} is listed twice");

    assert!(
      id.chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'),
      "{id}: ids are lowercase letters, digits and hyphens, so they name folders and pins"
    );

    for field in REQUIRED_TEXT {
      assert!(text(dataset, field).is_some(), "{id}: `{field}` must be non-empty");
    }

    assert!(
      STATUSES.contains(&text(dataset, "status").unwrap_or_default()),
      "{id}: status"
    );

    assert!(
      dataset
        .get("tier")
        .and_then(Value::as_integer)
        .is_some_and(|tier| (1..=3).contains(&tier)),
      "{id}: tier is 1, 2 or 3"
    );

    assert!(
      dataset
        .get("subjects")
        .and_then(Value::as_integer)
        .is_some_and(|n| n >= 0),
      "{id}: subjects"
    );

    for property in dataset
      .get("properties")
      .and_then(Value::as_array)
      .into_iter()
      .flatten()
    {
      assert!(
        property.as_integer().is_some_and(|p| (1..=5).contains(&p)),
        "{id}: properties are 1 to 5"
      );
    }

    for capability in strings(dataset, "capabilities") {
      assert!(
        Capability::from_name(capability).is_some(),
        "{id}: unknown capability {capability}"
      );
    }

    let evidence = strings(dataset, "evidence");

    assert!(
      !evidence.is_empty(),
      "{id}: every record cites what it was checked against"
    );

    for url in evidence
      .iter()
      .chain([&text(dataset, "access_url").unwrap_or_default()])
    {
      assert!(
        url.starts_with("https://") || url.starts_with("http://"),
        "{id}: {url} is not a URL"
      );
    }
  }

  Ok(())
}

#[test]
fn implemented_means_an_adapter_exists_and_planned_datasets_are_tier_one() -> TestResult {
  let registry = registry()?;
  let datasets = datasets(&registry)?;

  let implemented: HashSet<&str> = datasets
    .iter()
    .filter(|d| text(d, "status") == Some("implemented"))
    .filter_map(|d| text(d, "id"))
    .collect();

  let built: HashSet<&str> = IMPLEMENTED.iter().copied().collect();

  assert_eq!(
    implemented, built,
    "the registry's `implemented` datasets are exactly the-ingest's adapters"
  );

  for dataset in &datasets {
    let id = text(dataset, "id").unwrap_or("?");
    let status = text(dataset, "status").unwrap_or_default();

    assert_eq!(
      text(dataset, "adapter").is_some(),
      status == "implemented",
      "{id}: only an implemented dataset names its adapter"
    );

    if status != "candidate" {
      assert_eq!(
        dataset.get("tier").and_then(Value::as_integer),
        Some(1),
        "{id}: planned work is tier 1"
      );

      assert!(
        !strings(dataset, "capabilities").is_empty(),
        "{id}: planned datasets state expected capabilities"
      );
    }
  }

  Ok(())
}
