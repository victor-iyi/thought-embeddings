//! The experiment catalogue stays consistent, however few entries it holds: unique names, every number with its basis
//! and its dataset, and every experiment schedulable on the datasets it names.

use std::collections::{HashMap, HashSet};

use the::ir::{Capability, Requirement};
use toml::{Table, Value};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Basis fields a retrieval number must carry, or name in `unrecorded` when its source does not print them.
const RETRIEVAL_BASIS: [&str; 4] = ["gallery_size", "queries", "positives", "chance"];

/// String fields every evidence record carries.
const EVIDENCE_TEXT: [&str; 8] = [
  "kind",
  "metric",
  "gallery",
  "fit",
  "floor",
  "floor_verdict",
  "source",
  "locator",
];

/// What an evidence record measures; a retrieval number must carry its basis.
const EVIDENCE_KINDS: [&str; 2] = ["retrieval", "probe"];

/// Boolean labels every evidence record carries.
const EVIDENCE_FLAGS: [&str; 3] = ["stale", "test_selected", "verified"];

fn catalogue() -> Result<Table, Box<dyn std::error::Error>> {
  let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../experiments/catalog.toml");

  Ok(std::fs::read_to_string(path)?.parse()?)
}

fn registry() -> Result<Table, Box<dyn std::error::Error>> {
  let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../datasets/registry.toml");

  Ok(std::fs::read_to_string(path)?.parse()?)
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

/// Whether a capability list (by name) meets one requirement, parsed by the IR's own rule (`a|b` is met by either).
fn satisfies(capabilities: &HashSet<&str>, requirement: &str) -> Result<bool, Box<dyn std::error::Error>> {
  let held: Vec<Capability> = capabilities
    .iter()
    .filter_map(|name| Capability::from_name(name))
    .collect();

  Ok(Requirement::parse(requirement)?.met_by(&held))
}

/// Every table of the array `key`; none when the catalogue has no such entries yet.
fn tables<'a>(catalogue: &'a Table, key: &str) -> Vec<&'a Table> {
  catalogue
    .get(key)
    .and_then(Value::as_array)
    .into_iter()
    .flatten()
    .filter_map(Value::as_table)
    .collect()
}

/// Every `[[experiment]]`.
fn experiments(catalogue: &Table) -> Vec<&Table> {
  tables(catalogue, "experiment")
}

fn text<'a>(table: &'a Table, key: &str) -> Option<&'a str> {
  table
    .get(key)
    .and_then(Value::as_str)
    .filter(|value| !value.trim().is_empty())
}

fn evidence(experiment: &Table) -> impl Iterator<Item = &Table> {
  experiment
    .get("evidence")
    .and_then(Value::as_array)
    .into_iter()
    .flatten()
    .filter_map(Value::as_table)
}

fn number(table: &Table, key: &str) -> Option<f64> {
  #[expect(clippy::cast_precision_loss, reason = "catalogue counts are far below 2^52")]
  let integer = |n: i64| n as f64;

  table
    .get(key)
    .and_then(|value| value.as_float().or_else(|| value.as_integer().map(integer)))
}

#[test]
fn names_are_unique_and_honour_someone() -> TestResult {
  let catalogue = catalogue()?;
  assert_eq!(catalogue["schema"].as_integer(), Some(2));

  let experiments = experiments(&catalogue);

  let names: HashSet<&str> = experiments.iter().filter_map(|e| text(e, "name")).collect();
  assert_eq!(names.len(), experiments.len(), "experiment names must be unique");

  for experiment in &experiments {
    let name = text(experiment, "name").ok_or("every experiment has a name")?;

    for field in ["honours", "change", "role", "status"] {
      assert!(text(experiment, field).is_some(), "{name}: `{field}` must be non-empty");
    }
  }

  if let Some(default) = catalogue.get("default_objective").and_then(Value::as_table) {
    let objective = text(default, "name").ok_or("the default objective has a name")?;

    assert!(
      !names.contains(objective),
      "`{objective}` is the default objective, not an experiment"
    );
  }

  Ok(())
}

#[test]
fn every_number_carries_a_source_and_its_basis() -> TestResult {
  let catalogue = catalogue()?;
  let empty = Table::new();
  let sources = catalogue.get("sources").and_then(Value::as_table).unwrap_or(&empty);

  for (key, source) in sources {
    let source = source.as_table().ok_or("each source is a table")?;
    assert!(text(source, "path").is_some(), "source {key} has a path");

    assert!(
      text(source, "drive_id").is_some() || text(source, "repository").is_some(),
      "source {key} names a Drive file or a repository"
    );
  }

  for experiment in experiments(&catalogue) {
    let name = text(experiment, "name").unwrap_or("?");

    for record in evidence(experiment) {
      let metric = text(record, "metric").unwrap_or("?");
      let at = format!("{name}: {metric}");

      for field in EVIDENCE_TEXT {
        assert!(text(record, field).is_some(), "{at}: `{field}` must be non-empty");
      }

      for flag in EVIDENCE_FLAGS {
        assert!(
          record.get(flag).and_then(Value::as_bool).is_some(),
          "{at}: `{flag}` must be a boolean"
        );
      }

      assert!(number(record, "value").is_some(), "{at}: `value` must be a number");

      let source = text(record, "source").unwrap_or_default();

      assert!(
        sources.contains_key(source),
        "{at}: source `{source}` must be listed in [sources]"
      );

      let unrecorded: HashSet<&str> = record
        .get("unrecorded")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();

      for field in &unrecorded {
        assert!(
          RETRIEVAL_BASIS.contains(field),
          "{at}: only numeric basis fields may be `unrecorded`, not `{field}`"
        );

        assert!(
          !record.contains_key(*field),
          "{at}: `{field}` is both given and listed as unrecorded"
        );
      }

      let kind = text(record, "kind").unwrap_or_default();
      assert!(EVIDENCE_KINDS.contains(&kind), "{at}: unknown kind `{kind}`");

      // The kind is explicit, and a metric that reads as retrieval cannot be labelled out of the basis check.
      let lower = metric.to_lowercase();

      if ["top-", "rank", "percentile", "anchor"]
        .iter()
        .any(|word| lower.contains(word))
      {
        assert_eq!(kind, "retrieval", "{at}: a ranking metric is `kind = \"retrieval\"`");
      }

      if kind == "retrieval" {
        for field in RETRIEVAL_BASIS {
          assert!(
            record.contains_key(field) || unrecorded.contains(field),
            "{at}: retrieval numbers carry `{field}` or name it in `unrecorded`"
          );
        }
      }

      if record.get("verified").and_then(Value::as_bool) == Some(false) {
        assert!(
          text(record, "note").is_some(),
          "{at}: an unverified number says why in `note`"
        );
      }
    }
  }

  Ok(())
}

#[test]
fn hit_rates_and_chance_agree_with_their_counts() -> TestResult {
  let catalogue = catalogue()?;

  for experiment in experiments(&catalogue) {
    let name = text(experiment, "name").unwrap_or("?");

    for record in evidence(experiment) {
      let metric = text(record, "metric").unwrap_or("?");
      let is_hit_rate = metric.starts_with("held-out Top-1") && !metric.contains("lift");

      // A Top-1 rate is its hit count over its queries, to the four decimals quoted.
      if let (true, Some(value), Some(hits), Some(queries)) = (
        is_hit_rate,
        number(record, "value"),
        number(record, "hits"),
        number(record, "queries"),
      ) {
        assert!(
          (value - hits / queries).abs() < 5e-5,
          "{name}: {metric}: {value} != {hits}/{queries}"
        );
      }

      // On a full gallery, Top-1 chance is positives over gallery size; a gallery given without its positives is
      // the effective one Python prints (1/chance, in sentence-equivalents).
      let full = text(record, "gallery").is_some_and(|gallery| gallery.starts_with("full"));

      if let (true, true, Some(chance), Some(size)) = (
        is_hit_rate,
        full,
        number(record, "chance"),
        number(record, "gallery_size"),
      ) {
        let positives = number(record, "positives").unwrap_or(1.0);

        assert!(
          (chance - positives / size).abs() < 5e-5,
          "{name}: {metric}: chance {chance} != {positives}/{size}"
        );
      }
    }
  }

  Ok(())
}

#[test]
fn requirements_protocols_and_datasets_name_things_that_exist() -> TestResult {
  let catalogue = catalogue()?;
  let registry = registry()?;

  let datasets: HashSet<&str> = registry["dataset"]
    .as_array()
    .ok_or("the registry lists datasets")?
    .iter()
    .filter_map(|d| d["id"].as_str())
    .collect();

  let mut names = HashSet::new();

  for protocol in tables(&catalogue, "protocol") {
    let name = text(protocol, "name").ok_or("every protocol has a name")?;
    assert!(names.insert(name), "protocol {name} is listed twice");

    assert!(
      matches!(text(protocol, "scope"), Some("within" | "across")),
      "{name}: scope"
    );

    assert!(text(protocol, "description").is_some(), "{name}: description");

    assert!(
      protocol
        .get("min_subjects")
        .and_then(Value::as_integer)
        .is_some_and(|n| n >= 1)
    );

    for requirement in strings(protocol, "requires") {
      for option in requirement.split('|') {
        assert!(
          Capability::from_name(option).is_some(),
          "{name}: unknown capability {option}"
        );
      }
    }
  }

  for experiment in experiments(&catalogue) {
    let name = text(experiment, "name").ok_or("every experiment has a name")?;
    let requires = strings(experiment, "requires");

    assert!(!requires.is_empty(), "{name}: requires names at least one capability");

    for requirement in requires {
      for option in requirement.split('|') {
        assert!(
          Capability::from_name(option).is_some(),
          "{name}: unknown capability {option}"
        );
      }
    }

    let used = strings(experiment, "protocols");
    assert!(!used.is_empty(), "{name}: scored under at least one protocol");

    for protocol in used {
      assert!(names.contains(protocol), "{name}: unknown protocol {protocol}");
    }

    let scheduled = strings(experiment, "datasets");
    assert!(!scheduled.is_empty(), "{name}: scheduled on at least one dataset");

    for dataset in &scheduled {
      assert!(
        datasets.contains(dataset),
        "{name}: dataset {dataset} is not in datasets/registry.toml"
      );
    }

    for record in evidence(experiment) {
      let dataset =
        text(record, "dataset").ok_or_else(|| format!("{name}: every evidence record names its dataset"))?;

      assert!(
        datasets.contains(dataset),
        "{name}: evidence on unregistered dataset {dataset}"
      );
    }
  }

  Ok(())
}

#[test]
fn every_scheduled_experiment_fits_its_datasets_and_protocols() -> TestResult {
  let catalogue = catalogue()?;
  let registry = registry()?;

  let protocols: HashMap<&str, &Table> = tables(&catalogue, "protocol")
    .into_iter()
    .filter_map(|p| Some((text(p, "name")?, p)))
    .collect();

  let datasets: HashMap<&str, &Table> = registry["dataset"]
    .as_array()
    .ok_or("the registry lists datasets")?
    .iter()
    .filter_map(Value::as_table)
    .filter_map(|d| Some((text(d, "id")?, d)))
    .collect();

  for experiment in experiments(&catalogue) {
    let name = text(experiment, "name").unwrap_or("?");
    let scheduled = strings(experiment, "datasets");

    for protocol in strings(experiment, "protocols") {
      let protocol = protocols[protocol];
      let across = text(protocol, "scope") == Some("across");

      assert!(
        !across || scheduled.len() >= 2,
        "{name}: an across-dataset protocol needs at least two datasets"
      );

      for dataset in &scheduled {
        let card = datasets[dataset];
        let capabilities: HashSet<&str> = strings(card, "capabilities").into_iter().collect();

        for requirement in strings(experiment, "requires")
          .into_iter()
          .chain(strings(protocol, "requires"))
        {
          assert!(
            satisfies(&capabilities, requirement)?,
            "{name} on {dataset}: the registry's capabilities lack {requirement}"
          );
        }

        let subjects = card.get("subjects").and_then(Value::as_integer).unwrap_or(0);
        let needed = protocol.get("min_subjects").and_then(Value::as_integer).unwrap_or(1);

        assert!(
          subjects >= needed,
          "{name} on {dataset}: {subjects} subjects, the protocol needs {needed}"
        );
      }
    }
  }

  Ok(())
}
