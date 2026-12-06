//! `the ingest status` and `the datasets`: what is built, with the same keys the build printed and a total row.

use std::fs;

use the::store::Store;

use crate::common::{text, the};
use crate::{TestResult, corpus, json};

#[test]
fn status_of_an_empty_store_is_an_empty_json_array_and_a_hint_as_text() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");

  let structured = the(&store, &["--json", "ingest", "status"])?;
  assert!(structured.status.success(), "{}", text(&structured.stderr));

  assert_eq!(
    json(&structured)?,
    serde_json::json!([]),
    "--json prints JSON, built or not"
  );

  let plain = the(&store, &["ingest", "status"])?;

  assert!(
    text(&plain.stdout).starts_with("nothing built yet"),
    "{}",
    text(&plain.stdout)
  );

  Ok(())
}

#[test]
fn status_and_datasets_show_the_built_dataset_with_the_same_keys() -> TestResult {
  let (_work, source, store) = corpus(&[("resultsZAA_NR.mat", "A sentence.")])?;

  let built = json(&the(
    &store,
    &["--json", "ingest", "build", "--source", source.to_str().ok_or("utf-8")?],
  )?)?;

  let status = json(&the(&store, &["--json", "ingest", "status", "--dataset", "zuco1"])?)?;
  let row = &status[0];

  assert_eq!(row["dataset"], "zuco1");
  assert_eq!(row["index"]["key"], built["key"]);
  assert_eq!(row["source"]["key"], built["source"]);
  assert_eq!(row["source"]["index"]["verified"], false);

  let plain = text(&the(&store, &["ingest", "status"])?.stdout);
  assert!(plain.contains("resultsZAA_NR.mat"), "{plain}");
  assert!(plain.contains("unchecked"), "the unit's parity: {plain}");
  assert!(plain.contains("UNVERIFIED (run `the ingest verify`)"), "{plain}");
  assert!(plain.lines().any(|line| line.starts_with("total ")), "{plain}");

  let datasets = json(&the(&store, &["--json", "datasets"])?)?;

  let zuco = datasets
    .as_array()
    .ok_or("an array")?
    .iter()
    .find(|d| d["registry"]["id"] == "zuco1")
    .ok_or("zuco1")?;

  assert_eq!(zuco["built"]["key"], built["key"]);
  assert_eq!(zuco["built"]["recordings"], 1);
  assert_eq!(zuco["built"]["verified"], false);

  let table = text(&the(&store, &["datasets"])?.stdout);
  let key = built["key"].as_str().ok_or("a key")?;

  // The fixture carries no neural samples, so no subject counts.
  assert!(
    table.contains(&format!("built {} (unverified): 1 recordings, 0 subjects;", &key[..12])),
    "{table}"
  );

  Ok(())
}

/// A size as `the` prints it (`512 B`, `36.3 KiB`) in bytes, as the printed figure states it.
fn printed_bytes(cell: &str) -> Result<f64, Box<dyn std::error::Error>> {
  let (figure, unit) = cell.split_once(' ').ok_or("a figure and a unit")?;

  let scale = match unit {
    "B" => 1_u32,
    "KiB" => 1 << 10,
    "MiB" => 1 << 20,
    other => return Err(format!("unit {other}").into()),
  };

  Ok(figure.parse::<f64>()? * f64::from(scale))
}

#[test]
fn status_totals_every_column_over_the_units() -> TestResult {
  let (_work, source, store) = corpus(&[("resultsZAA_NR.mat", "One."), ("resultsZAB_SR.mat", "Two words.")])?;

  let built = the(
    &store,
    &["ingest", "build", "--source", source.to_str().ok_or("utf-8")?],
  )?;

  assert!(built.status.success(), "{}", text(&built.stderr));

  let status = json(&the(&store, &["--json", "ingest", "status"])?)?;
  let units = status[0]["source"]["index"]["units"].as_array().ok_or("units")?;

  assert_eq!(units.len(), 2);

  let groups: Vec<String> = units[0]["bytes"].as_object().ok_or("bytes")?.keys().cloned().collect();

  let source_total: u64 = ["resultsZAA_NR.mat", "resultsZAB_SR.mat"]
    .iter()
    .map(|name| fs::metadata(source.join(name)).map(|m| m.len()))
    .sum::<Result<_, _>>()?;

  let mut expected = vec![source_total];

  for group in &groups {
    expected.push(units.iter().filter_map(|unit| unit["bytes"][group].as_u64()).sum());
  }

  let plain = text(&the(&store, &["ingest", "status"])?.stdout);

  let total = plain
    .lines()
    .find(|line| line.starts_with("total "))
    .ok_or("a total row")?;

  // Every cell is "<figure> <unit>"; pair the words back up.
  let words: Vec<&str> = total.split_whitespace().skip(1).collect();
  let cells: Vec<String> = words.chunks(2).map(|pair| pair.join(" ")).collect();

  assert_eq!(cells.len(), expected.len(), "{total}");

  for (cell, bytes) in cells.iter().zip(&expected) {
    // A size is printed truncated to a tenth of its unit: never above the true count, less than a tenth below it.
    let printed = printed_bytes(cell)?;
    let tenth = printed_bytes(&format!("0.1 {}", cell.split_once(' ').ok_or("a unit")?.1))?;

    #[expect(clippy::cast_precision_loss, reason = "fixture sizes are far below 2^53")]
    let exact = *bytes as f64;

    assert!(
      printed <= exact && exact < printed + tenth.max(1.0),
      "{cell} for {bytes} bytes: {total}"
    );

    assert!(*bytes > 0, "the fixture fills every column");
  }

  Ok(())
}

#[test]
fn status_shows_a_dataset_whose_source_index_alone_is_pinned() -> TestResult {
  let (_work, source, store) = corpus(&[("resultsZAA_NR.mat", "One.")])?;

  let built = the(
    &store,
    &["ingest", "build", "--source", source.to_str().ok_or("utf-8")?],
  )?;

  assert!(built.status.success(), "{}", text(&built.stderr));

  Store::open(&store)?.unpin(&the::ir::DatasetId::from_static("zuco1").pin())?;

  let status = json(&the(&store, &["--json", "ingest", "status"])?)?;
  assert_eq!(status[0]["dataset"], "zuco1");
  assert!(status[0]["index"].is_null(), "the dataset index is no longer pinned");
  assert!(status[0]["source"]["key"].is_string(), "{status}");

  let plain = text(&the(&store, &["ingest", "status"])?.stdout);
  assert!(plain.starts_with("source index "), "only the source table: {plain}");
  assert!(plain.contains("resultsZAA_NR.mat"), "{plain}");

  Ok(())
}
