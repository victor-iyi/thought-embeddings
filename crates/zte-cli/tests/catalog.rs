//! The experiment catalogue stays consistent with what the design document states.

use std::collections::HashSet;

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn catalogue_matches_the_design() -> TestResult {
  let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../experiments/catalog.toml");
  let catalogue: toml::Table = std::fs::read_to_string(path)?.parse()?;

  let experiments = catalogue["experiment"]
    .as_array()
    .ok_or("experiment must be an array")?;
  let names: HashSet<&str> = experiments.iter().filter_map(|e| e["name"].as_str()).collect();
  assert_eq!(names.len(), experiments.len(), "experiment names must be unique");
  assert_eq!(
    experiments.len(),
    14,
    "12 entries built on legacy configs, plus kutas (new) and wolpaw-anchors (a study)"
  );

  let legacy: HashSet<&str> = experiments
    .iter()
    .flat_map(|e| e["legacy"].as_array().into_iter().flatten())
    .filter_map(toml::Value::as_str)
    .filter(|path| {
      std::path::Path::new(path)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("yaml"))
    })
    .collect();
  assert_eq!(legacy.len(), 13, "13 of Python's 80 configs are carried forward");

  let skipped: i64 = catalogue["skipped"]
    .as_table()
    .ok_or("skipped must be a table")?
    .values()
    .filter_map(toml::Value::as_integer)
    .sum();
  assert_eq!(skipped, 67, "the skipped configs must account for the other 67");
  Ok(())
}
